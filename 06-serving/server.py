"""server.py —— FastAPI + SSE 的 OpenAI 兼容壳（清单第 1 项）。

它只做三件事，别的都在 `runtime.py` 里：
  · HTTP 形状 → `RuntimeConfig` / `Engine`
  · 每来一个请求就 `runtime.submit()`，然后**异步**把 token 流出去
  · `/metrics` 直接吐 Prometheus 文本

⚠️ 这个文件**没有在本机跑过**（沙箱里没有 fastapi/uvicorn，也没有 GPU）。
   它的核心逻辑（令牌搬移、TTFT/ITL 记账、取消、超时）在 `_selftest_runtime.py`
   里用 `FakeEngine` 跑过 10 个用例。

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

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

import protocol
from runtime import RuntimeConfig, ServingRuntime

LOG = logging.getLogger("serving")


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

    @app.get("/healthz")
    async def healthz():
        return {"ok": True, "uptime_s": time.time() - app.state.t0,
                "step": rt.n_steps}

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
            text = engine.tokenizer.decode(h.consumed_text_ids(),
                                           skip_special_tokens=True)
            return JSONResponse(protocol.chat_response(
                model=model_name, rid=rid, created=created, text=text,
                prompt_tokens=h.n_prompt, completion_tokens=h.n_consumed,
                finish_reason=protocol.to_openai_finish(h.finish_reason)))

        async def gen():
            keepalive_s = 5.0
            deadline = time.perf_counter() + keepalive_s
            try:
                while True:
                    rt.wait_tokens(h, 0.05)
                    new = h.take_new()
                    if new:
                        ids = list(new)
                        text = engine.tokenizer.decode(ids, skip_special_tokens=True)
                        yield protocol.sse(protocol.chat_chunk(
                            model=model_name, rid=rid, created=created, text=text))
                        deadline = time.perf_counter() + keepalive_s
                    if h.done:
                        break
                    if time.perf_counter() > deadline:
                        yield protocol.sse_comment()      # 防止中间层掐连接
                        deadline = time.perf_counter() + keepalive_s
                    await asyncio.sleep(0)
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
                    fresh, done = rt.wait_tokens(h, 0.05)
                    if fresh:
                        yield protocol.sse({"rid": h.rid, "delta": {
                            "token_ids": list(fresh)}})
                        deadline = time.perf_counter() + 5.0
                    if done:
                        break
                    if time.perf_counter() > deadline:
                        yield protocol.sse_comment()
                        deadline = time.perf_counter() + 5.0
                    await asyncio.sleep(0)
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
                "prompt_ids 必须是非空整数数组", "bad_request", ""))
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
    from engine import PagedEngine
    eng = PagedEngine(args.model, num_blocks=args.num_blocks,
                      block_size=args.block_size, max_rows=args.max_running,
                      kv_dtype=args.kv_dtype)
    if args.kv_dtype == "int8":
        eng.calibrate(eng.tokenizer(args.calib_prompt)["input_ids"])
    if args.graph:
        eng.capture()
    return eng


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="toy LLM serving（分页 KV + 连续批处理）")
    ap.add_argument("--model", required=True, help="本地 HF 目录")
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
    ap.add_argument("--graph", action="store_true", help="捕获 decode CUDA Graph")
    ap.add_argument("--kv-dtype", choices=("fp16", "int8"), default="fp16")
    ap.add_argument("--calib-prompt", default="请用一句话介绍你自己。")
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--timeout-s", type=float, default=300.0)
    ap.add_argument("--log-level", default="info")
    args = ap.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    eng = build_engine(args)
    cfg = RuntimeConfig(num_blocks=args.num_blocks, block_size=args.block_size,
                        max_running=args.max_running, max_waiting=args.max_waiting,
                        max_prefill_tokens=args.max_prefill_tokens,
                        max_model_len=args.max_model_len, policy=args.policy,
                        prefix_cache=not args.no_prefix_cache,
                        default_max_new=args.max_new,
                        eos_token=getattr(eng.tokenizer, "eos_token_id", None),
                        request_timeout_s=args.timeout_s)
    cfg.check()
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
