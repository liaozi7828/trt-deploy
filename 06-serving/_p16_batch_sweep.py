"""把 GPU 榨干：一步多塞几行，看吞吐最高能到多少。

上一轮的结论：一步 16 行时 GPU 只忙 5.7 ms，一步却有 8.94 ms，利用率 58.6%；
而且 5.7 ms 里 GPU 只跑到约 175 GB/s（峰值 314 GB/s）——每步读一遍 1 GB 权重，
16 行摊不薄。所以这一轮只做两件事：

  1. 把一步的行数从 16 拉到 32 / 48（补上对应尺寸的图，KV 池够用）；
  2. 同一个引擎里量"每张图一次 replay 的 GPU 时间"，算出每步的等效带宽
     与"如果一步接一步不停，这个行数能到多少 tok/s"。

吞吐口径与之前完全一致：48 条请求、prompt 256（前 192 共享）、输出 64、
continuous + 前缀缓存 + compile(decode) + 图，只改 max_running。

用法：
    python _p16_batch_sweep.py --model ~/.cache/.../snapshots/<hash>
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
WEIGHT_GB_FP16 = 0.99       # Qwen2.5-0.5B：494M 参数 × 2 字节


def build_items(args):
    import workload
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
    return items


def bench(fn, iters: int = 20) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts)


def run_one(args, max_running: int, items) -> dict:
    from engine import PagedEngine
    from runtime import RuntimeConfig, ServingRuntime
    from _p2_sched import GpuSampler

    eng = PagedEngine(args.model, num_blocks=args.num_blocks, block_size=16,
                      max_rows=max_running)
    cfg = RuntimeConfig(num_blocks=args.num_blocks, block_size=16,
                        max_running=max_running, max_prefill_tokens=1024,
                        default_max_new=args.output_len,
                        admit_mode="continuous", prefix_cache=True)

    t0 = time.perf_counter()
    eng.enable_compile_decode()
    eng.capture()
    build_s = time.perf_counter() - t0

    # 每张图一次 replay 的 GPU 时间（这一步只算 GPU，不含主机）
    graph_ms: dict[int, float] = {}
    for s in eng.graph_sizes:
        g = eng._graphs[s]
        eng._stage_scratch(s)
        graph_ms[s] = round(bench(lambda g=g: g.replay()), 2)

    rt = ServingRuntime(eng, cfg)

    def drain(handles) -> None:
        while any(not h.done for h in handles):
            if not rt.step_once():
                time.sleep(0.0005)
    drain([rt.submit(list(range(5000, 5000 + 32)), max_new=4) for _ in range(2)])

    handles = [rt.submit(it.prompt_ids, max_new=it.output_len) for it in items]
    rows_seen = 0
    t_first = time.perf_counter()
    host_ms = 0.0
    with GpuSampler() as sampler:
        while any(not h.done for h in handles):
            t1 = time.perf_counter()
            busy = rt.step_once()
            host_ms += (time.perf_counter() - t1) * 1000.0
            if busy:
                rows_seen += 1
            else:
                time.sleep(0.0005)
    wall = time.perf_counter() - t_first
    util = sampler.mean
    done = [h for h in handles if h.done]
    tokens = sum(len(h.tokens) for h in done)
    itl = sorted(h.itl_ms for h in done if h.itl_ms > 0)
    ttft = sorted(h.ttft_ms for h in done if h.ttft_ms > 0)
    e2e = sorted(h.e2e_ms for h in done if h.e2e_ms > 0)

    def pct(v: list[float], p: float) -> float:
        if not v:
            return 0.0
        k = max(0, min(len(v) - 1, int(round((len(v) - 1) * p / 100.0))))
        return v[k]

    # 一步接一步不停时的等效吞吐（只用图时间，不含主机）——这是"榨干"的上界
    top = max(graph_ms) if graph_ms else 0
    ideal_tok_s = round(top / (graph_ms[top] / 1000.0), 1) if top else 0.0

    out = {
        "max_running": max_running,
        "wall_s": round(wall, 3),
        "tokens": tokens,
        "tok_s": round(tokens / wall, 1),
        "steps": rt.n_steps,
        "host_step_ms": round(host_ms, 1),
        "gpu_util_pct": round(util, 1),
        "itl_p50": round(pct(itl, 50), 2),
        "ttft_p50": round(pct(ttft, 50), 1),
        "e2e_p99": round(pct(e2e, 99), 1),
        "graph_ms": {str(k): v for k, v in sorted(graph_ms.items())},
        "graph_gbs": {str(k): round(WEIGHT_GB_FP16 / (v / 1000.0), 0)
                      for k, v in sorted(graph_ms.items())},
        "ideal_tok_s_if_back_to_back": ideal_tok_s,
        "build_s": round(build_s, 1),
    }
    # 关键：每步确实塞满了 max_running 行吗？看平均 tokens/步
    out["tokens_per_step"] = round(tokens / max(1, rt.n_steps), 2)
    print(f"max_running={max_running:<3} {out['tok_s']:>7.1f} tok/s  "
          f"ITL {out['itl_p50']:>5.2f} ms  步 {out['steps']:>4}  "
          f"util {out['gpu_util_pct']:>5.1f}%  "
          f"上界 {ideal_tok_s:>6.1f}  {out['tokens_per_step']:>5.1f} tok/步  "
          f"（建 {build_s:.0f} s）")
    for s, ms in sorted(graph_ms.items()):
        print(f"    图 {s:>2} 行：{ms:>5.2f} ms  ≈ {WEIGHT_GB_FP16/(ms/1000.0):>4.0f} GB/s  "
              f"上界 {s/(ms/1000.0):>6.0f} tok/s")
    del rt, eng
    torch.cuda.empty_cache()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--requests", type=int, default=48)
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--output-len", type=int, default=64)
    ap.add_argument("--num-blocks", type=int, default=2048)
    ap.add_argument("--sizes", default="16,32,48")
    ap.add_argument("--out", default=str(OUT_DIR / "batch_sweep.json"))
    args = ap.parse_args()
    sizes = [int(x) for x in args.sizes.split(",") if x.strip()]
    items = build_items(args)

    rows = []
    for mr in sizes:
        rows.append(run_one(args, mr, items))

    best = max(rows, key=lambda r: r["tok_s"])
    payload = {"requests": args.requests, "prompt_len": args.prompt_len,
               "output_len": args.output_len, "weight_gb": WEIGHT_GB_FP16,
               "runs": rows, "best_max_running": best["max_running"],
               "best_tok_s": best["tok_s"]}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    print(f"\n最高 {best['tok_s']} tok/s @ max_running={best['max_running']}"
          f"（相对 16 行 969.7 是 {best['tok_s']/969.7:.2f} 倍）")
    print(f"结果写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
