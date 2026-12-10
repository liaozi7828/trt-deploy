"""把一步 decode 拆成「GPU 在算」和「GPU 在等主机」，并校准 NVML 那个百分比。

`_p2_sched.py` 报的 58.6% 来自 `nvidia-smi --query-gpu=utilization.gpu`。这个数在
WSL2 上到底能不能信，先校准：跑 3 秒纯算力循环（大矩阵乘），同期采样，如果它顶到
~100%，说明这个指标本身可信，58.6% 就是真的。

再拆一步：
  - `eng.decode()` 里：launch 图（异步，立刻返回）→ D2H 拷 token（`tolist()` 会等）
  - `eng.decode()` 外：调度器选谁上、更新块表/位置、统计、拼下一批

三个量分开量：
  1. 只 launch、不等：`replay()` 的墙钟（纯主机成本）
  2. launch + 同步：GPU 真算完要多久
  3. launch + 取回 token：一步的实际下限
利用率的上限就是 2 / (一步墙钟)。

用法：
    python _p15_step_split.py --model ~/.cache/.../snapshots/<hash>
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

OUT_DIR = Path(__file__).resolve().parent / "data"
SHARED = 192


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--requests", type=int, default=16)
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--output-len", type=int, default=48)
    ap.add_argument("--max-running", type=int, default=16)
    ap.add_argument("--num-blocks", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", default=str(OUT_DIR / "step_split.json"))
    args = ap.parse_args()

    import workload
    from engine import PagedEngine
    from runtime import RuntimeConfig, ServingRuntime
    from _p2_sched import GpuSampler

    eng = PagedEngine(args.model, num_blocks=args.num_blocks, block_size=16,
                      max_rows=args.max_running)
    ids = eng.tokenizer("请介绍一下你自己。" * 32)["input_ids"][: args.prompt_len]
    ids = (ids * (args.prompt_len // max(1, len(ids)) + 1))[: args.prompt_len]
    items = workload.generate(workload.WorkloadSpec(
        n_requests=args.requests, qps=0.0,
        prompt=workload.LengthDist(median=args.prompt_len, sigma=0.05,
                                   lo=args.prompt_len, hi=args.prompt_len),
        output=workload.LengthDist(median=args.output_len, sigma=0.2,
                                   lo=args.output_len, hi=args.output_len),
        seed=7), 32000)
    pre = list(range(1000, 1000 + SHARED))
    for it in items:
        it.prompt_ids[:SHARED] = pre
    cfg = RuntimeConfig(num_blocks=args.num_blocks, block_size=16,
                        max_running=args.max_running, max_prefill_tokens=1024,
                        default_max_new=args.output_len,
                        admit_mode="continuous", prefix_cache=True)

    eng.enable_compile_decode()
    eng.capture()

    # ---- 校准 NVML：3 秒纯算力 ----
    a = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
    b = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
    torch.cuda.synchronize()
    t_end = time.perf_counter() + 3.0
    n_mm = 0
    with GpuSampler() as sampler:
        while time.perf_counter() < t_end:
            a @ b
            n_mm += 1
        torch.cuda.synchronize()
    nvml_calib = sampler.mean

    # ---- 图的三档成本（16 行稳态） ----
    size = eng._graph_for(args.max_running)
    graph = eng._graphs[size] if size is not None else None

    def bench(fn, iters: int) -> float:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        torch.cuda.synchronize()
        return statistics.median(ts)

    launch_ms = sync_ms = tolist_ms = float("nan")
    if graph is not None:
        launch_ms = bench(lambda: graph.replay(), args.iters)
        def sync_only() -> None:
            graph.replay()
            torch.cuda.synchronize()
        sync_ms = bench(sync_only, args.iters)
        def sync_tolist() -> None:
            graph.replay()
            _ = eng.tokbuf[: args.max_running, 0].tolist()
        tolist_ms = bench(sync_tolist, args.iters)

    # ---- 真跑一段，量 step 内外的墙钟 ----
    rt = ServingRuntime(eng, cfg)
    inner = {"ms": 0.0, "n": 0}
    outer = {"ms": 0.0}
    orig_decode = eng.decode

    def timed_decode(*a, **kw):
        t = time.perf_counter()
        out = orig_decode(*a, **kw)
        inner["ms"] += (time.perf_counter() - t) * 1000.0
        inner["n"] += 1
        return out

    eng.decode = timed_decode

    def drain(handles) -> None:
        while any(not h.done for h in handles):
            if not rt.step_once():
                time.sleep(0.0005)
    drain([rt.submit(list(range(5000, 5000 + 32)), max_new=4) for _ in range(2)])

    handles = [rt.submit(it.prompt_ids, max_new=it.output_len) for it in items]
    steps = 0
    t0 = time.perf_counter()
    while any(not h.done for h in handles):
        t = time.perf_counter()
        busy = rt.step_once()
        outer["ms"] += (time.perf_counter() - t) * 1000.0
        steps += 1
        if not busy:
            time.sleep(0.0005)
    wall = (time.perf_counter() - t0) * 1000.0
    torch.cuda.synchronize()

    tokens = sum(len(h.tokens) for h in handles)
    payload = {
        "requests": args.requests,
        "max_running": args.max_running,
        "steps": steps,
        "wall_ms": round(wall, 1),
        "tok_s": round(tokens / (wall / 1000.0), 1),
        "step_ms": round(wall / max(1, steps), 2),
        "decode_calls": inner["n"],
        "decode_ms_per_call": round(inner["ms"] / max(1, inner["n"]), 2),
        "host_outside_decode_ms": round((wall - inner["ms"]) / max(1, steps), 2),
        "gpu_share_pct": round(100.0 * inner["ms"] / wall, 1),
        "graph_launch_ms": round(launch_ms, 3),
        "graph_sync_ms": round(sync_ms, 2),
        "graph_tolist_ms": round(tolist_ms, 2),
        "nvml_calib_pct": round(nvml_calib, 1),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    print(f"NVML 校准（3 秒满算力）：{nvml_calib:.1f}%")
    if graph is not None:
        print(f"图 16 行：launch {launch_ms:.3f} ms（纯主机） / "
              f"launch+sync {sync_ms:.2f} ms（GPU 真算完） / "
              f"launch+tolist {tolist_ms:.2f} ms（取回 token）")
    print(f"实跑 {steps} 步、{payload['decode_calls']} 次 decode 调用，"
          f"一步 {payload['step_ms']:.2f} ms")
    print(f"  decode 调用内 {payload['decode_ms_per_call']:.2f} ms/次，"
          f"调用外（调度器+统计）{payload['host_outside_decode_ms']:.2f} ms/步")
    print(f"  GPU 折算份额 {payload['gpu_share_pct']:.1f}%，"
          f"{payload['tok_s']:.1f} tok/s")
    print(f"结果写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
