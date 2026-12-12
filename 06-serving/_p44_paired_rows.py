"""同一进程里配对比较"512 行 / 12288 块"与"192 行 / 8192 块"。

为什么非做不可：这台机器降频（457/682/990/1560 MHz 来回跳），跨运行比 tok/s
会被时钟污染 —— 之前 192 行 11961 与 512 行 8851 就是两次独立运行跑出来的。
这里一个进程、一套引擎（max_rows=512、12288 块，两个 arm 共用），交替若干轮，
每轮开跑前探一次当前算力，最后报**每轮配对比值**的中位，而不是两次运行的比值。

两个 arm 的区别只在 runtime 的配置上：
    A（192）max_running=192, num_blocks=8192, 192 条请求
    B（512）max_running=512, num_blocks=12288, 512 条请求
（引擎的池子按 12288 块建，A 只从 0..8191 里分配，不冲突。）

用法：
    $PY _p44_paired_rows.py --model "$M" --rounds 3
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--shared", type=int, default=192)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--prefill-batch", type=int, default=16)
    ap.add_argument("--prefill-tokens", type=int, default=4096)
    ap.add_argument("--peak", type=float, default=33.7)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--arms", default="192:8192,512:12288",
                    help="每项 rows:num_blocks")
    args = ap.parse_args()

    import torch
    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.cache_size_limit = 64

    from engine import PagedEngine
    from runtime import RuntimeConfig, ServingRuntime
    from _p2_sched import GpuSampler
    from _p23_scale import calibrate, parse_sizes_wide, run_one

    arms = []
    for spec in args.arms.split(","):
        rows, blocks = spec.split(":")
        arms.append((int(rows), int(blocks)))
    max_rows = max(r for r, _ in arms)
    num_blocks = max(b for _, b in arms)
    per_req = -(-(args.prompt_len + args.output_len) // args.block_size)
    assert per_req * max_rows <= num_blocks, "块数装不下最大那一档"

    print(f"arms {arms}  max_rows {max_rows}  num_blocks {num_blocks}")
    t0 = time.perf_counter()
    eng = PagedEngine(args.model, num_blocks=num_blocks,
                      block_size=args.block_size, max_rows=max_rows)
    eng.enable_compile_decode()
    sizes = parse_sizes_wide(max_rows, 32)
    eng.capture(sizes)
    print(f"建 {time.perf_counter() - t0:.1f} s，{len(eng._graphs)} 张图", flush=True)

    mcfg = eng.model.config
    h, ff, nl = mcfg.hidden_size, mcfg.intermediate_size, mcfg.num_hidden_layers
    args.n_body = nl * (4 * h * h + 3 * h * ff)
    args.n_head = mcfg.vocab_size * h

    cal_best = 0.0
    samples: dict[int, list[dict]] = {r: [] for r, _ in arms}
    for rnd in range(args.rounds):
        order = arms if rnd % 2 == 0 else list(reversed(arms))
        for rows, blocks in order:
            cal = calibrate()
            cal_best = max(cal_best, cal)
            a = argparse.Namespace(**vars(args))
            a.num_blocks = blocks
            a.no_prefix_cache = False   # 与 `_p23_scale.py` 默认一致
            out = run_one(eng, a, rows, RuntimeConfig, ServingRuntime, GpuSampler,
                          cal=cal, cal_best=max(cal_best, cal))
            out["round"] = rnd
            out["num_blocks_cfg"] = blocks
            out["cal"] = round(cal, 2)
            samples[rows].append(out)
            print(f"  轮 {rnd} rows {rows:4d} blocks {blocks:5d}: {out['tok_s']:8.1f} tok/s "
                  f"一步 {out['step_ms_median']:6.2f} ms  算力 {cal:.1f} TFLOP/s", flush=True)

    print("\n== 每档取中位 ==")
    for rows, _ in arms:
        got = samples[rows]
        tok = statistics.median([o["tok_s"] for o in got])
        step = statistics.median([o["step_ms_median"] for o in got])
        norm = statistics.median([o["tok_s_norm"] for o in got])
        print(f"  rows {rows:4d}: {tok:8.1f} tok/s（归一 {norm:8.1f}）  一步 {step:6.2f} ms  "
              f"TTFT p50 {statistics.median([o['ttft_p50_ms'] for o in got]):7.1f} ms  "
              f"util {statistics.median([o['gpu_util_pct'] for o in got]):5.1f}%")

    # 配对比值：同一轮里 B/A
    lo, hi = arms[0][0], arms[-1][0]
    ratios = []
    for i in range(min(len(samples[lo]), len(samples[hi]))):
        a, b = samples[lo][i], samples[hi][i]
        ratios.append(b["tok_s"] / a["tok_s"])
        print(f"  轮 {i}: {hi} 行 / {lo} 行 = {ratios[-1]:.3f}")
    if ratios:
        print(f"\n配对比值中位 {statistics.median(ratios):.3f}"
              f"（min {min(ratios):.3f} / max {max(ratios):.3f}）")

    out_path = HERE / "data" / "paired_rows.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps({
        "arms": [{"rows": r, "num_blocks": b} for r, b in arms],
        "rounds": args.rounds, "max_rows": max_rows, "num_blocks": num_blocks,
        "samples": {str(r): samples[r] for r, _ in arms},
        "ratios": ratios,
        "ratio_median": statistics.median(ratios) if ratios else None,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
