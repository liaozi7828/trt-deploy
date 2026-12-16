"""server.py —— FastAPI + SSE 的 OpenAI 兼容壳（清单第 1 项）。

它只做三件事，别的都在 `runtime.py` 里：
  · HTTP 形状 → `RuntimeConfig` / `Engine`
  · 每来一个请求就 `runtime.submit()`，然后**异步**把 token 流出去
  · `/metrics` 直接吐 Prometheus 文本

⚠️ 这个文件在 WSL + RTX 5060 Laptop 上真跑过（裸机 `_w31_gpu_serve.sh` 的等价命令、
   容器里 `bash _w31_gpu_serve.sh`）：流式逐 token 分帧、非流式带 timings、`/metrics`、
   SIGTERM 优雅退出都验过。没有 GPU 的机器上跑 `bash _w24_fake_server.sh`（桩引擎，
   15 项 HTTP 断言）。核心逻辑（令牌搬移、TTFT/ITL 记账、取消、超时）另有
   `_selftest_runtime.py` 的 12 个用例在 `FakeEngine` 上做回归。

启动：
    python server.py --model ~/models/Qwen2.5-0.5B-Instruct \
        --num-blocks 2048 --max-running 16 --graph
然后：
    curl -N http://127.0.0.1:8000/v1/chat/completions \
      -H 'Content-Type: application/json' \
      -d '{"model":"qwen","messages":[{"role":"user","content":"你好"}],"stream":true}'
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import signal
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

import calib_text
import protocol
from runtime import RuntimeConfig, ServingRuntime

LOG = logging.getLogger("serving")

# 流式接口的轮询间隔（秒）。`wait_tokens` 内部是 Condition.wait，不是忙轮询，
# 所以 5 ms 的代价可以忽略；用 50 ms 时实测**首帧被自己延迟了 30–50 ms**
#（非流式 TTFT 30.6 ms vs 流式 59.9 ms，差的就是这个轮询粒度）。
POLL_S = 0.005


# ---------------------------------------------------------------- 请求体解析
def _messages_to_prompt(tokenizer, messages, enable_thinking: bool = False) -> str:
    """把 OpenAI 的 messages 转成模型输入。

    优先用 tokenizer 的 chat template（Qwen2.5 有）；没有就退化成
    "role: content" 拼接，并在日志里警告一次 —— 静默用错模板会让输出
    看起来"能跑但不对"，比直接报错更难查。
    """
    if not messages:
        raise ValueError("messages 不能为空")
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=enable_thinking) if "enable_thinking" in (
                tokenizer.apply_chat_template.__doc__ or "") else \
            tokenizer.apply_chat_template(messages, tokenize=False,
                                          add_generation_prompt=True)
    LOG.warning("tokenizer 没有 chat_template，退化成 'role: content' 拼接")
    return "".join(f"{m.get('role', 'user')}: {m.get('content', '')}\n" for m in messages)


def create_app(engine, cfg: RuntimeConfig, *, model_name: str = "qwen") -> FastAPI:
    rt = ServingRuntime(engine, cfg)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        rt.start()
        LOG.info("serving 起来：%s", engine.describe())
        try:
            yield
        finally:
            rt.stop()
            LOG.info("serving 停止")

    app = FastAPI(title="toy llm serving", lifespan=lifespan)
    app.state.rt = rt

    @app.get("/")
    async def root():
        # 浏览器直接打开会打 "/"，给它一句话指路；否则日志里全是 404，
        # 看日志的人会以为服务没起好（第一次自测时确实发生了）。
        return {"service": "p6 · 手写 LLM serving",
                "endpoints": ["/healthz", "/metrics", "/v1/chat/completions",
                              "/v1/completions", "/v1/stream"]}

    @app.get("/favicon.ico")
    async def favicon():
        return Response(status_code=204)        # 免掉浏览器那条无意义的 404

    @app.get("/healthz")
    async def healthz():
        # engine 字段是给容器/集群用的：同一个镜像既能起真引擎也能起桩引擎，
        # 出问题时第一句话要能回答"这台机器上跑的到底是哪个"。
        return {"ok": True, "uptime_s": time.time() - app.state.t0,
                "step": rt.n_steps, "engine": type(engine).__name__,
                "running": rt.sched.n_running, "waiting": rt.sched.n_waiting}

    @app.get("/metrics")
    async def metrics():
        return PlainTextResponse(rt.metrics_text(), media_type="text/plain; version=0.0.4")

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        stream = bool(body.get("stream", False))
        messages = body.get("messages") or []
        max_new = int(body.get("max_tokens") or cfg.default_max_new)
        rid = protocol.new_rid()
        created = int(time.time())
        try:
            prompt_text = _messages_to_prompt(engine.tokenizer, messages,
                                              bool(body.get("enable_thinking", False)))
            ids = engine.tokenizer(prompt_text, return_tensors=None)["input_ids"]
            h = rt.submit(ids, max_new=max_new)
        except Exception as exc:                       # noqa: BLE001
            return JSONResponse(status_code=400,
                                content=protocol.error_body(str(exc), "bad_request", rid))

        if not stream:
            try:
                await asyncio.get_running_loop().run_in_executor(
                    None, rt.wait_done, h, 600.0)
            except Exception as exc:                   # noqa: BLE001
                return JSONResponse(status_code=500,
                                    content=protocol.error_body(str(exc), "engine", rid))
            # wait_done 成功返回时已把游标推到底（剩下的 token 都交给调用方了），
            # 所以这里取全量即可；不要再手动改 h.n_consumed，那会把
            # "谁负责推进游标"变成两处逻辑。
            gen_ids = h.generated_ids()
            text = engine.tokenizer.decode(gen_ids, skip_special_tokens=True)
            return JSONResponse(protocol.chat_response(
                model=model_name, rid=rid, created=created, text=text,
                prompt_tokens=h.n_prompt, completion_tokens=len(gen_ids),
                finish_reason=protocol.to_openai_finish(h.finish_reason),
                timings={"ttft_ms": round(h.ttft_ms, 3),
                         "e2e_ms": round(h.e2e_ms, 3),
                         "itl_ms": round(h.itl_ms, 3),
                         "queue_ms": round(h.queue_ms, 3)}))

        async def gen():
            keepalive_s = 5.0
            deadline = time.perf_counter() + keepalive_s
            try:
                while True:
                    # 取数只用 **h.take_new()**（非阻塞、推游标），不要用
                    # rt.wait_tokens()。两条路都试过，都不能用：
                    #  · wait_tokens 是阻塞的（Condition.wait）；放在事件循环里
                    #    会把 uvicorn 写 socket 的回调一起饿死；
                    #  · 丢到 asyncio.to_thread 里也没用 —— 引擎线程在做
                    #    Python 级派发，GIL 被它攥着，to_thread 的回调要等它
                    #    松手。实测 32 个 token 只吐 1 帧、且是在请求结束后
                    #    一次性到达（服务端插桩：gen ENTER @ t，poll 返回
                    #    32 个 token 时已经是 t+795 ms，那时请求早就 done）。
                    # 非阻塞取数 + 真 sleep（不是 sleep(0)）才让出 GIL 与 I/O。
                    new = h.take_new()
                    if new:
                        text = engine.tokenizer.decode(list(new),
                                                       skip_special_tokens=True)
                        yield protocol.sse(protocol.chat_chunk(
                            model=model_name, rid=rid, created=created, text=text))
                        deadline = time.perf_counter() + keepalive_s
                    if h.done:
                        break
                    if time.perf_counter() > deadline:
                        yield protocol.sse_comment()      # 防止中间层掐连接
                        deadline = time.perf_counter() + keepalive_s
                    await asyncio.sleep(POLL_S)
                yield protocol.sse(protocol.chat_chunk(
                    model=model_name, rid=rid, created=created,
                    finish_reason=protocol.to_openai_finish(h.finish_reason)))
                yield protocol.sse_text("[DONE]")
            except asyncio.CancelledError:                 # 客户端断开
                rt.cancel(h, "client_disconnected")
                raise
            except Exception as exc:                       # noqa: BLE001
                yield protocol.sse(protocol.error_body(str(exc), "stream", rid))

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers=protocol.SSE_HEADERS)

    @app.post("/v1/stream")
    async def stream_ids(request: Request):
        """压测专用的流式接口：直接收 `prompt_ids`，吐 `token_ids`。

        为什么不复用 `/v1/chat/completions`：那条路要过 chat template 和
        detokenize，压测时会把 CPU 时间算到吞吐里（而且不同输入长度会让
        tokenizer 成为瓶颈）。这条接口只测**调度 + 引擎**。
        """
        body = await request.json()
        ids = body.get("prompt_ids")
        if not isinstance(ids, list) or not ids:
            return JSONResponse(status_code=400, content=protocol.error_body(
                "prompt_ids 必须是非空整数数组", "bad_request", 0))
        max_new = int(body.get("max_tokens") or cfg.default_max_new)
        h = rt.submit([int(x) for x in ids], max_new=max_new)

        async def gen():
            deadline = time.perf_counter() + 5.0
            try:
                while True:
                    fresh = h.take_new()      # 非阻塞；理由见 chat 那条流式
                    if fresh:
                        yield protocol.sse({"rid": h.rid, "delta": {
                            "token_ids": list(fresh)}})
                        deadline = time.perf_counter() + 5.0
                    if h.done:
                        break
                    if time.perf_counter() > deadline:
                        yield protocol.sse_comment()
                        deadline = time.perf_counter() + 5.0
                    await asyncio.sleep(POLL_S)
                yield protocol.sse({"rid": h.rid, "finish_reason":
                                    protocol.to_openai_finish(h.finish_reason),
                                    "ttft_ms": round(h.ttft_ms, 3)})
                yield protocol.sse_text("[DONE]")
            except asyncio.CancelledError:
                rt.cancel(h, "client_disconnected")
                raise
            except Exception as exc:                       # noqa: BLE001
                yield protocol.sse(protocol.error_body(str(exc), "stream", h.rid))

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers=protocol.SSE_HEADERS)

    @app.post("/v1/completions")
    async def completions(request: Request):
        """给压测用的最小接口：直接收 prompt_ids，省掉 chat template 的干扰。"""
        body = await request.json()
        ids = body.get("prompt_ids")
        if not isinstance(ids, list) or not ids:
            return JSONResponse(status_code=400, content=protocol.error_body(
                "prompt_ids 必须是非空整数数组", "bad_request", None))
        max_new = int(body.get("max_tokens") or cfg.default_max_new)
        h = rt.submit([int(x) for x in ids], max_new=max_new)
        try:
            await asyncio.get_running_loop().run_in_executor(
                None, rt.wait_done, h, 600.0)
        except Exception as exc:                       # noqa: BLE001
            return JSONResponse(status_code=500,
                                content=protocol.error_body(str(exc), "engine", h.rid))
        return JSONResponse({"rid": h.rid, "token_ids": h.consumed_text_ids(),
                             "finish_reason": protocol.to_openai_finish(h.finish_reason),
                             "ttft_ms": round(h.ttft_ms, 3),
                             "e2e_ms": round(h.e2e_ms, 3)})

    app.state.t0 = time.time()
    return app


def build_engine(args):
    if args.engine == "fake":
        from run_bench import FakeEngine
        return FakeEngine(step_ms=args.fake_step_ms)
    from engine import PagedEngine
    eng = PagedEngine(args.model, num_blocks=args.num_blocks,
                      block_size=args.block_size, max_rows=args.max_running,
                      kv_dtype=args.kv_dtype)
    if args.kv_dtype == "int8":
        eng.calibrate(eng.tokenizer(args.calib_prompt)["input_ids"],
                      margin=args.calib_margin)
    if args.int8_weights:
        # 标定必须在 enable_int8 之前（量化之后 hook 收到的是 int8 模块的入口）。
        sm = (eng.calibrate_int8(eng.tokenizer(args.int8_calib_prompt)["input_ids"],
                                 alpha=args.int8_alpha)
              if args.int8_alpha > 0 else None)
        keep = tuple(s for s in args.int8_keep.split(",") if s)
        n = eng.enable_int8(layers=True, head=args.int8_head, keep=keep, smooth=sm)
        print(f"  int8 权重：{n} 个 Linear 换掉（head "
              f"{'int8' if args.int8_head else 'fp16'}，留 fp16 {keep or '无'}，"
              f"alpha {args.int8_alpha}）")
    if args.compile_decode:
        # 硬约束：先编译、再捕获图（enable_compile_decode 会把旧图清掉）。
        eng.enable_compile_decode()
    if args.graph:
        sizes = (PagedEngine.wide_graph_sizes(args.max_running, args.graph_step_high)
                 if args.graph_step_high > 0 else None)
        eng.capture(sizes)
        print(f"  CUDA Graph：{len(eng.graph_sizes)} 张（行数 {list(eng.graph_sizes)}）")
    return eng


def warmup(engine, cfg: RuntimeConfig, *, n_new: int = 2) -> float:
    """起 HTTP 之前把一次性开销打热，返回耗时（ms）。

    为什么必须有这一步：进程内**第一次** forward 要付三笔一次性账——cuBLAS/cuDNN
    的算法启发式、Triton kernel 的首次加载（编译缓存命中也要几十毫秒）、以及
    PyTorch 的 CUDA context 懒初始化。这些都不属于任何一条请求，但如果不预热，
    它们会整笔摊到**第一个真实用户的 TTFT** 上（实测 30 token 的 prompt TTFT
    388 ms，而 prefill 本身只要约 26 ms）。

    用**一次性 runtime**（独立 Allocator）跑，这样正式 runtime 的 `/metrics` 里
    不会多出一个 2 token 的假请求；引擎的 KV 池被写过不影响后续——每一行写入都会
    整体重设块表。
    """
    rt = ServingRuntime(engine, cfg)
    ids = [int(x) for x in engine.tokenizer("你好", add_special_tokens=False)["input_ids"]]
    if not ids:
        ids = [1]
    t0 = time.perf_counter()
    h = rt.submit(ids, max_new=n_new)
    rt.run_until_idle()
    rt.wait_done(h, 120.0)
    return (time.perf_counter() - t0) * 1000.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="toy LLM serving（分页 KV + 连续批处理）")
    ap.add_argument("--engine", choices=("real", "fake"), default="real",
                    help="fake = 不碰 GPU 的桩引擎，用来在无显卡机器上验 HTTP/SSE/调度")
    ap.add_argument("--fake-step-ms", type=float, default=6.0,
                    help="--engine fake 时每个 decode 步的模拟耗时")
    ap.add_argument("--model", default=None, help="本地 HF 目录（--engine fake 时可省）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--num-blocks", type=int, default=2048, help="KV 物理块数")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-running", type=int, default=16)
    ap.add_argument("--max-waiting", type=int, default=256)
    ap.add_argument("--max-prefill-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--policy", choices=("fcfs", "short_first"), default="fcfs")
    ap.add_argument("--admit-mode", choices=("continuous", "wave"),
                    default="continuous",
                    help="wave = 等一波全跑完再准入（continuous batching 的对照组）")
    ap.add_argument("--graph", action="store_true", help="捕获 decode CUDA Graph")
    ap.add_argument("--kv-dtype", choices=("fp16", "int8"), default="fp16")
    ap.add_argument("--calib-prompt", default=calib_text.CALIB_LONG,
                    help="int8 KV 的标定样本（默认约 200 token；短样本会让 per-channel 低估）")
    ap.add_argument("--calib-margin", type=float, default=1.0,
                    help="scale 安全系数（≥1，短样本时可抬到 1.2–1.5 兜底）")
    ap.add_argument("--int8-weights", action="store_true",
                    help="把层内 Linear 换成 int8 W8A8（保留哪些 fp16 见 --int8-keep）")
    ap.add_argument("--int8-keep", default="o_proj,down_proj,k_proj,v_proj",
                    help="int8 时保留 fp16 的子模块名（逗号分隔）：k/v 的 N=128 太窄，"
                         "量化反而更慢；o/down 是精度敏感项")
    ap.add_argument("--int8-head", action="store_true",
                    help="LM head 也量化成 int8（默认留 fp16：量化 head 会掉好几个点）")
    ap.add_argument("--int8-alpha", type=float, default=0.5,
                    help="SmoothQuant 平滑指数（0=不做平滑，只做 W8A8）")
    ap.add_argument("--int8-calib-prompt", default=calib_text.CALIB_LONG,
                    help="int8 权重标定样本（默认约 200 token，与 KV 标定同一条）")
    ap.add_argument("--compile-decode", action="store_true",
                    help="decode 一步用 torch.compile 编（实测 +10%%；必须先编译再捕获图）")
    ap.add_argument("--graph-step-high", type=int, default=0,
                    help="capture 的图尺寸在 256 行以上每多少行一张（0=只用 2 的幂）")
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--no-warmup", action="store_true",
                    help="跳过启动预热（只在你确定要测冷启动时用）")
    ap.add_argument("--timeout-s", type=float, default=300.0)
    ap.add_argument("--log-level", default="info")
    args = ap.parse_args(argv)
    if args.engine == "real" and not args.model:
        ap.error("--engine real 时必须给 --model")
    if args.engine == "fake" and args.kv_dtype == "int8":
        ap.error("--engine fake 不支持 --kv-dtype int8（没有 KV 池可量化）")
    if args.engine == "fake" and args.int8_weights:
        ap.error("--engine fake 不支持 --int8-weights（桩引擎没有可量化的 Linear 层）")
    if args.engine == "fake" and args.compile_decode:
        ap.error("--engine fake 不支持 --compile-decode")
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    eng = build_engine(args)
    cfg = RuntimeConfig(num_blocks=args.num_blocks, block_size=args.block_size,
                        max_running=args.max_running, max_waiting=args.max_waiting,
                        max_prefill_tokens=args.max_prefill_tokens,
                        max_model_len=args.max_model_len, policy=args.policy,
                        prefix_cache=not args.no_prefix_cache,
                        admit_mode=args.admit_mode,
                        default_max_new=args.max_new,
                        eos_token=getattr(eng.tokenizer, "eos_token_id", None),
                        request_timeout_s=args.timeout_s)
    cfg.check()
    if not args.no_warmup:
        try:
            ms = warmup(eng, cfg)
            LOG.info("预热完成 %.1f ms（这笔开销本来会摊到第一个请求的 TTFT 上）", ms)
        except Exception as exc:                       # noqa: BLE001
            LOG.warning("预热失败（不影响服务，但第一个请求会更慢）：%r", exc)
    app = create_app(eng, cfg)

    import uvicorn
    sig = {"stop": False}

    def _graceful(*_a):                                 # noqa: ARG001
        sig["stop"] = True

    for s in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(s, _graceful)
        except Exception:                               # noqa: BLE001
            pass
    LOG.info("KV %s", eng.describe())
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":                              # pragma: no cover
    raise SystemExit(main())
