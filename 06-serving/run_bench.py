"""run_bench.py —— 到达率 → 吞吐 → 尾延迟的扫描（清单第 2 项）。

两种引擎，输出的**列完全一样**，这样两边的表可以直接拼在一起：
  · `--engine fake`：假引擎（每步 `sleep(fake_step_ms)`），不需要 GPU。
    它的用处不是"假装有性能"，而是**验证调度器在过载下的行为**：
    拒绝率、排队时间、TTFT 随 QPS 的拐点。本机（无卡）就能跑。
  · `--engine real`：真引擎（Qwen2.5 + 分页 KV + 可选 CUDA Graph）。

口径（写进输出，避免拿错数字）：
  · `tok/s = 已结束请求的生成 token 数 / 墙钟`
  · `TTFT` 从 `submit` 算到第一个 token 可用（含排队时间）
  · 过载判据：拒绝数 > 0 或 p99 TTFT > 5×p50

用法：
    python run_bench.py --engine fake --qps 2,4,8,16 --requests 64
    python run_bench.py --engine real --model ~/models/Qwen2.5-0.5B-Instruct \
        --qps 1,2,4 --requests 32 --graph
"""

from __future__ import annotations

import argparse
import json
import random
import time

import calib_text
import workload
from runtime import RuntimeConfig, ServingRuntime
from stats import percentile


# --------------------------------------------------------------- 假引擎
class FakeTokenizer:
    """给 FakeEngine 用的假分词器，只为让 HTTP 层能跑通。

    它必须提供 server.py 实际用到的那几个接口：`__call__`（返回
    `{"input_ids": [...]}`）、`decode`、`eos_token_id`。**故意不提供
    `apply_chat_template`** —— 这样 server 会走它自己的退化分支（把
    messages 拼成 "role: content"），顺带把那条分支也测到。

    编码方式：每个字符映射成 `ord(ch) % 30000 + 1`，不是真实词表，但满足
    "同一个字符串每次编出同一串 id" 这个唯一被依赖的性质。
    """

    eos_token_id: int | None = None

    def __call__(self, text: str, return_tensors=None, add_special_tokens: bool = True,
                 **_kw) -> dict:                              # noqa: ARG002
        return {"input_ids": [ord(c) % 30000 + 1 for c in str(text)]}

    def decode(self, ids, skip_special_tokens: bool = True) -> str:   # noqa: ARG002
        return "".join(f"<{int(i)}>" for i in ids)


class FakeEngine:
    """不碰 GPU 的引擎：token 用确定性伪随机，单步 `sleep(step_ms)` 模拟耗时。

    `prefill` 永远返回一个 token（和真引擎一致）；`decode` 每行返回一个。
    它**不是**为了模拟真实性能，而是为了让调度器在"有成本"的前提下被压测。
    """

    def __init__(self, step_ms: float = 6.0, vocab: int = 32000,
                 prefill_ms_per_token: float = 0.06,
                 prefill_fixed_ms: float = 20.0, seed: int = 0) -> None:
        self.step_ms = float(step_ms)
        self.vocab = int(vocab)
        self.prefill_ms_per_token = float(prefill_ms_per_token)
        self.prefill_fixed_ms = float(prefill_fixed_ms)
        self.rng = random.Random(seed)
        self.n_decode_steps = 0
        self.n_prefill_calls = 0
        self.n_prefill_tokens = 0
        self.tokenizer = FakeTokenizer()

    def _tok(self) -> int:
        return self.rng.randrange(1, self.vocab)

    def prefill(self, rid: int, chunk: list[int], start: int,
                blocks: list[int]) -> int:                # noqa: ARG002
        self.n_prefill_calls += 1
        self.n_prefill_tokens += len(chunk)
        # 固定开销 + 按 token 线性的部分。真实机器上一次 forward 的 CPU 派发
        # 约 17–26 ms（p5 M0 的实测），这一项与 token 数几乎无关 —— 不建模它，
        # TTFT 会显示成 0.0x ms，整张表就失去意义。
        time.sleep((self.prefill_fixed_ms
                    + self.prefill_ms_per_token * len(chunk)) / 1000.0)
        return self._tok()

    def prefill_rows(self, rids: list[int], chunks: list[list[int]],
                     starts: list[int],
                     blocks_list: list[list[int]]) -> dict[int, int]:
        """批量 prefill：固定开销只付一次，token 部分线性相加。"""
        self.n_prefill_calls += 1
        n = sum(len(c) for c in chunks)
        self.n_prefill_tokens += n
        time.sleep((self.prefill_fixed_ms + self.prefill_ms_per_token * n) / 1000.0)
        return {rid: self._tok() for rid in rids}

    def decode(self, rids: list[int], toks: list[int], positions: list[int],
               blocks_list: list[list[int]]) -> dict[int, int]:   # noqa: ARG002
        self.n_decode_steps += 1
        time.sleep(self.step_ms / 1000.0)
        return {rid: self._tok() for rid in rids}

    def copy_block(self, src: int, dst: int) -> None:      # noqa: ARG002
        return None

    def adopt_prefix(self, rid: int, tokens: list[int]) -> None:   # noqa: ARG002
        return None

    def describe(self) -> str:
        return (f"FakeEngine（每步 {self.step_ms:.2f} ms；prefill "
                f"{self.prefill_fixed_ms:.1f} ms 固定 + "
                f"{self.prefill_ms_per_token:.3f} ms/token）")


def build_engine(args):
    if args.engine == "fake":
        return FakeEngine(step_ms=args.fake_step_ms)
    from engine import PagedEngine
    eng = PagedEngine(args.model, num_blocks=args.num_blocks,
                      block_size=args.block_size, max_rows=args.max_running,
                      kv_dtype=args.kv_dtype)
    if args.kv_dtype == "int8":
        eng.calibrate(eng.tokenizer(args.calib_prompt)["input_ids"],
                      margin=args.calib_margin)
    if args.graph:
        eng.capture()
        print(f"  CUDA Graph：{len(eng.graph_sizes)} 张（行数 {list(eng.graph_sizes)}）")
    return eng


def _warmup(rt: ServingRuntime, n: int) -> None:
    """先跑几条并**丢弃**：第一次前向要付 cuBLAS 启发式、Triton autotune、
    显存池增长。实测同一进程里连跑两遍同样的 qps=1，第二遍 TTFT p50 从
    117.7 ms 掉到 33.0 ms —— 不预热就把一次性成本算进了第一个请求。

    刻意用与真实负载不同的 token（1000..1063），否则会把前缀缓存"预热"掉，
    真实负载的第一批请求会白捡一次命中，测出来的 TTFT 同样偏乐观。
    """
    if n <= 0:
        return
    hs = [rt.submit(list(range(1000, 1064)), max_new=8) for _ in range(n)]
    while any(not h.done for h in hs):
        if not rt.step_once():
            time.sleep(0.0005)


def run_one(engine, cfg: RuntimeConfig, args, qps: float) -> dict:
    """按 Poisson 到达跑一批请求，返回这一档的汇总。"""
    rt = ServingRuntime(engine, cfg)
    _warmup(rt, args.warmup)
    spec = workload.WorkloadSpec(
        n_requests=args.requests, qps=qps,
        prompt=workload.LengthDist(median=args.prompt_median,
                                   sigma=args.prompt_sigma,
                                   lo=args.prompt_min, hi=args.prompt_max),
        output=workload.LengthDist(median=args.output_median,
                                   sigma=args.output_sigma,
                                   lo=args.output_min, hi=args.output_max),
        seed=args.seed)
    items = workload.generate(spec, args.vocab)
    if args.shared_prefix > 0:
        # 把所有 prompt 的前 N 个 token 换成一模一样的前缀（测 prefix caching）
        pre = list(range(1000, 1000 + args.shared_prefix))
        for it in items:
            if len(it.prompt_ids) >= args.shared_prefix:
                it.prompt_ids[:args.shared_prefix] = pre
            else:
                it.prompt_ids = pre[:args.shared_prefix] + it.prompt_ids

    t0 = time.perf_counter()
    handles = []
    rejected = 0
    next_i = 0
    n = len(items)
    # 开环压测的墙钟下界就是「最后一条的到达时刻」= (n-1)/qps；先把它打出来，
    # 免得看着像卡死（qps=1、120 条 → 至少 2 分钟，期间本来就没多少日志）。
    if qps and qps > 0:
        print(f"  └ 开环：qps={qps}、{n} 条 → 墙钟下界约 {max(0.0, (n - 1) / qps):.1f} s",
              flush=True)
    t_report = time.perf_counter()
    while next_i < n or rt.sched.n_active > 0:
        now_mid = time.perf_counter()
        while next_i < n and (t0 + items[next_i].arrival) <= now_mid:
            it = items[next_i]
            try:
                handles.append(rt.submit(it.prompt_ids, max_new=it.output_len))
            except Exception:                       # noqa: BLE001  排队满/过长
                rejected += 1
            next_i += 1
        if next_i < n and rt.sched.n_active == 0:
            # 空闲但还没到下一个到达时刻：直接快进（不空转墙钟）
            gap = (t0 + items[next_i].arrival) - time.perf_counter()
            if gap > 0:
                time.sleep(min(gap, 0.05))
        busy = rt.step_once()
        # 每 2 秒打一行进度：这是"没卡死"的唯一证据
        if time.perf_counter() - t_report >= 2.0:
            done_now = sum(1 for h in handles if h.done)
            print(f"    送达 {next_i}/{n} · 完成 {done_now}/{n} · "
                  f"在跑 {rt.sched.n_active} · 拒绝 {rejected} · "
                  f"已用 {time.perf_counter() - t0:.1f}s", flush=True)
            t_report = time.perf_counter()
        if not busy and next_i >= n:
            break
    wall = time.perf_counter() - t0

    done = [h for h in handles if h.done and not h.cancelled]
    tokens = sum(len(h.tokens) for h in done)
    ttft = sorted(h.ttft_ms for h in done if h.ttft_ms > 0)
    itl = sorted(h.itl_ms for h in done if h.itl_ms > 0)
    e2e = sorted(h.e2e_ms for h in done if h.e2e_ms > 0)
    return {
        "qps_target": qps,
        "requests": n,
        "rejected": rejected,
        "done": len(done),
        "wall_s": round(wall, 4),
        "tokens": tokens,
        "tok_s": round(tokens / wall, 2) if wall > 0 else 0.0,
        "ttft_p50": round(percentile(ttft, 50), 2),
        "ttft_p95": round(percentile(ttft, 95), 2),
        "ttft_p99": round(percentile(ttft, 99), 2),
        "itl_p50": round(percentile(itl, 50), 3),
        "itl_p99": round(percentile(itl, 99), 3),
        "e2e_p50": round(percentile(e2e, 50), 2),
        "e2e_p99": round(percentile(e2e, 99), 2),
        "preemptions": rt.sched.n_preempt,
        "prefix_hit_tokens": rt.sched.n_prefix_hit_tokens,
        "steps": rt.n_steps,
        "decode_calls": getattr(engine, "n_decode_steps", 0),
    }


def _fmt(rows: list[dict]) -> str:
    head = (f"{'qps':>6} {'req':>5} {'rej':>4} {'done':>5} {'tok/s':>9} "
            f"{'TTFTp50':>9} {'TTFTp99':>9} {'ITLp50':>8} {'E2Ep99':>9} "
            f"{'抢占':>5} {'命中tok':>8}")
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(
            f"{r['qps_target']:>6.1f} {r['requests']:>5} {r['rejected']:>4} "
            f"{r['done']:>5} {r['tok_s']:>9.1f} {r['ttft_p50']:>9.1f} "
            f"{r['ttft_p99']:>9.1f} {r['itl_p50']:>8.2f} {r['e2e_p99']:>9.1f} "
            f"{r['preemptions']:>5} {r['prefix_hit_tokens']:>8}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="到达率 → 吞吐 → 尾延迟扫描")
    ap.add_argument("--engine", choices=("fake", "real"), default="fake")
    ap.add_argument("--qps", default="2,4,8",
                    help="逗号分隔的到达率（0 = 全部同时到达）")
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--prompt-median", type=int, default=128)
    ap.add_argument("--prompt-sigma", type=float, default=0.6)
    ap.add_argument("--prompt-min", type=int, default=16)
    ap.add_argument("--prompt-max", type=int, default=1024)
    ap.add_argument("--output-median", type=int, default=64)
    ap.add_argument("--output-sigma", type=float, default=0.5)
    ap.add_argument("--output-min", type=int, default=8)
    ap.add_argument("--output-max", type=int, default=256)
    ap.add_argument("--shared-prefix", type=int, default=0,
                    help=">0 时所有 prompt 共享前 N 个 token（测 prefix caching）")
    # 调度参数
    ap.add_argument("--num-blocks", type=int, default=1024)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-running", type=int, default=16)
    ap.add_argument("--max-waiting", type=int, default=256)
    ap.add_argument("--max-prefill-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--policy", choices=("fcfs", "short_first"), default="fcfs")
    ap.add_argument("--admit-mode", choices=("continuous", "wave"),
                    default="continuous",
                    help="wave = 等一波全跑完再准入（continuous batching 的对照组）")
    ap.add_argument("--no-prefix-cache", action="store_true")
    # 引擎参数
    ap.add_argument("--model", default="")
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--kv-dtype", choices=("fp16", "int8"), default="fp16")
    ap.add_argument("--calib-prompt", default=calib_text.CALIB_LONG,
                    help="int8 KV 的标定样本（默认约 200 token；短样本会让 per-channel 低估）")
    ap.add_argument("--calib-margin", type=float, default=1.0,
                    help="scale 安全系数（≥1，短样本时可抬到 1.2–1.5 兜底）")
    ap.add_argument("--fake-step-ms", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--warmup", type=int, default=2,
                    help="测量前先跑几条并丢弃（默认 2）。第一次前向要付 cuBLAS "
                         "启发式 / Triton autotune / 显存池增长——实测同一份配置连跑"
                         "两次，第二次 TTFT 从 117.7 掉到 33.0 ms；不预热等于把一次性"
                         "成本摊到第一个请求上。0 = 不预热（只用于演示这个陷阱）")
    ap.add_argument("--out", default="", help="把每档结果写成 JSON")
    args = ap.parse_args(argv)

    if args.engine == "real" and not args.model:
        ap.error("--engine real 必须给 --model")
    engine = build_engine(args)
    cfg = RuntimeConfig(num_blocks=args.num_blocks, block_size=args.block_size,
                        max_running=args.max_running, max_waiting=args.max_waiting,
                        max_prefill_tokens=args.max_prefill_tokens,
                        max_model_len=args.max_model_len, policy=args.policy,
                        prefix_cache=not args.no_prefix_cache,
                        admit_mode=args.admit_mode)
    cfg.check()
    print(f"引擎：{engine.describe()}")
    print(f"配置：{args.num_blocks} 块 × {args.block_size} token · "
          f"max_running {args.max_running} · policy {args.policy} · "
          f"admit {args.admit_mode} · prefix_cache {cfg.prefix_cache}")

    rows = []
    for q in [float(x) for x in args.qps.split(",") if x.strip()]:
        r = run_one(engine, cfg, args, q)
        rows.append(r)
        print(f"\n[qps={q}] 完成 {r['done']}/{r['requests']} · "
              f"拒绝 {r['rejected']} · {r['tok_s']} tok/s · "
              f"TTFT p50 {r['ttft_p50']} / p99 {r['ttft_p99']} ms")
    print("\n" + _fmt(rows))

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"engine": engine.describe(), "rows": rows}, f,
                      ensure_ascii=False, indent=2)
        print(f"\n已写 {args.out}")
    return 0


if __name__ == "__main__":                          # pragma: no cover
    raise SystemExit(main())
