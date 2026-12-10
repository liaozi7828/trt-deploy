"""把一步的时间拆成：decode 调用 / prefill 调用 / 其余（调度器 + 统计）。

为什么单独写一个：`_p16_batch_sweep.py` 只报"步数 × 墙钟"，`_p15_step_split.py`
的"调用外"里混着它自己的簿记（每步算 `now`、拼 `_after_prefill` 的入参）。
这里在**真实 Runtime** 上跑，只给 `engine.decode / prefill / prefill_rows`
套一层计时，其余一律算作"主机段"，因此三段之和就是一步的总墙钟。

用法：
    bash run.sh p6 _p19_step_host.py --model ... --max-running 48
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT_DIR = Path(__file__).resolve().parent / "data"


def build_items(n: int, prompt_len: int, output_len: int):
    from _p16_batch_sweep import build_items as _b
    return _b(argparse.Namespace(requests=n, prompt_len=prompt_len,
                                 output_len=output_len))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--requests", type=int, default=48)
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--output-len", type=int, default=64)
    ap.add_argument("--max-running", type=int, default=48)
    ap.add_argument("--num-blocks", type=int, default=2048)
    ap.add_argument("--out", default=str(OUT_DIR / "step_host.json"))
    args = ap.parse_args()

    import torch
    from engine import PagedEngine
    from runtime import RuntimeConfig, ServingRuntime
    from _p2_sched import GpuSampler

    eng = PagedEngine(args.model, num_blocks=args.num_blocks, block_size=16,
                      max_rows=args.max_running)
    cfg = RuntimeConfig(num_blocks=args.num_blocks, block_size=16,
                        max_running=args.max_running, max_prefill_tokens=1024,
                        default_max_new=args.output_len,
                        admit_mode="continuous", prefix_cache=True)
    eng.enable_compile_decode()
    eng.capture()

    acc = {"decode": 0.0, "prefill": 0.0, "prefill_rows": 0.0,
           "n_decode": 0, "n_prefill": 0, "n_prefill_rows": 0,
           "decode_rows": 0, "prefill_rows_rows": 0}

    def wrap(name):
        orig = getattr(eng, name)

        def timed(*a, **k):
            t = time.perf_counter()
            try:
                return orig(*a, **k)
            finally:
                acc[name] += time.perf_counter() - t
                acc["n_" + name] += 1
                if name == "decode":
                    acc["decode_rows"] += len(a[0])
                elif name == "prefill_rows":
                    acc["prefill_rows_rows"] += len(a[0])
        return timed

    for name in ("decode", "prefill", "prefill_rows"):
        setattr(eng, name, wrap(name))

    rt = ServingRuntime(eng, cfg)

    def drain(handles) -> None:
        while any(not h.done for h in handles):
            if not rt.step_once():
                time.sleep(0.0005)

    # 预热：编译 + 图捕获 + 首次分配
    drain([rt.submit(list(range(5000, 5000 + 32)), max_new=4) for _ in range(2)])
    for k in acc:
        acc[k] = 0
    rt.n_steps = 0

    items = build_items(args.requests, args.prompt_len, args.output_len)
    handles = [rt.submit(it.prompt_ids, max_new=it.output_len) for it in items]
    step_ms: list[float] = []
    busy_steps = 0
    t_first = time.perf_counter()
    with GpuSampler() as sampler:
        while any(not h.done for h in handles):
            t1 = time.perf_counter()
            busy = rt.step_once()
            step_ms.append((time.perf_counter() - t1) * 1000.0)
            if busy:
                busy_steps += 1
            else:
                time.sleep(0.0005)
    wall = time.perf_counter() - t_first
    util = sampler.mean

    tokens = sum(len(h.tokens) for h in handles if h.done)
    steps = rt.n_steps
    decode_ms = acc["decode"] * 1000.0
    prefill_ms = acc["prefill"] * 1000.0
    prefill_rows_ms = acc["prefill_rows"] * 1000.0
    total_ms = sum(step_ms)
    rest_ms = total_ms - decode_ms - prefill_ms - prefill_rows_ms
    step_ms_sorted = sorted(step_ms)
    out = {
        "max_running": args.max_running,
        "requests": args.requests,
        "wall_s": round(wall, 3),
        "tok_s": round(tokens / wall, 1),
        "tokens": tokens,
        "steps": steps,
        "busy_steps": busy_steps,
        "tokens_per_step": round(tokens / max(1, steps), 2),
        "gpu_util_pct": round(util, 1),
        "step_ms_median": round(step_ms_sorted[len(step_ms_sorted) // 2], 2),
        "step_ms_p90": round(step_ms_sorted[int(0.9 * (len(step_ms_sorted) - 1))], 2),
        "decode": {"calls": acc["n_decode"], "ms": round(decode_ms, 1),
                   "ms_per_call": round(decode_ms / max(1, acc["n_decode"]), 2),
                   "rows_per_call": round(acc["decode_rows"] / max(1, acc["n_decode"]), 1),
                   "share_pct": round(100 * decode_ms / total_ms, 1)},
        "prefill": {"calls": acc["n_prefill"], "ms": round(prefill_ms, 1),
                    "ms_per_call": round(prefill_ms / max(1, acc["n_prefill"]), 2),
                    "share_pct": round(100 * prefill_ms / total_ms, 1)},
        "prefill_rows": {"calls": acc["n_prefill_rows"], "ms": round(prefill_rows_ms, 1),
                         "ms_per_call": round(prefill_rows_ms / max(1, acc["n_prefill_rows"]), 2),
                         "rows_per_call": round(acc["prefill_rows_rows"] / max(1, acc["n_prefill_rows"]), 1),
                         "share_pct": round(100 * prefill_rows_ms / total_ms, 1)},
        "host_rest": {"ms": round(rest_ms, 1),
                      "ms_per_step": round(rest_ms / max(1, steps), 2),
                      "share_pct": round(100 * rest_ms / total_ms, 1)},
        "sum_ms": round(total_ms, 1),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False),
                              encoding="utf-8")
    print(f"{out['tok_s']} tok/s  wall {out['wall_s']} s  util {out['gpu_util_pct']}%  "
          f"step 中位 {out['step_ms_median']} ms")
    print(f"  decode      {decode_ms:7.1f} ms ({out['decode']['share_pct']:>4.1f}%)  "
          f"{acc['n_decode']} 次 × {out['decode']['ms_per_call']} ms  "
          f"{out['decode']['rows_per_call']} 行/次")
    print(f"  prefill     {prefill_ms:7.1f} ms ({out['prefill']['share_pct']:>4.1f}%)  "
          f"{acc['n_prefill']} 次 × {out['prefill']['ms_per_call']} ms")
    print(f"  prefill_rows{prefill_rows_ms:7.1f} ms ({out['prefill_rows']['share_pct']:>4.1f}%)  "
          f"{acc['n_prefill_rows']} 次 × {out['prefill_rows']['ms_per_call']} ms  "
          f"{out['prefill_rows']['rows_per_call']} 行/次")
    print(f"  主机段      {rest_ms:7.1f} ms ({out['host_rest']['share_pct']:>4.1f}%)  "
          f"{out['host_rest']['ms_per_step']} ms/步")
    print(f"结果写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
