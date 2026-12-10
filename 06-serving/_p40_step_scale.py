"""一步的吞吐随行数怎么变：只量 decode 一步，不带 prefill/TTFT/队列。

为什么不用 `_p23_scale.py` 那种"跑完整服务再算 tok/s"：那样一次运行里混着
prefill、排队、TTFT、请求退出的尾巴，任何一处抖动都会污染结论；而且这张卡的
SM 时钟会跟着负载在 457–1560 MHz 之间自己跳，跨运行没法比。

这里一个进程、一套引擎、同一条图缓存，只把行数从 H 改成 H'，交替跑、
每档取中位；每轮开头先用 2048³ 的 matmul 探一次当前算力，用来判断这一轮
是不是又在降频。

用法：
    $PY _p40_step_scale.py --model "$M" --heights 128,192,256,320,384,448,512
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
# 每行每步的算力（ctx=384、24 层、0.5B 模型；`_p25_shape.py` 与本文件同口径）
FLOP_PER_ROW = 1.054e9


def bench(fn, iters: int, warm: int = 3) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def clock_probe(repeats: int = 3) -> float:
    """当前算力，TFLOP/s。用来发现"这一轮是不是被降频了"。"""
    a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    b = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    for _ in range(2):
        a @ b
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        a @ b
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return 2 * 2048 ** 3 / best / 1e12


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--heights", default="128,192,256,320,384,448,512")
    ap.add_argument("--ctx", type=int, default=384)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    heights = [int(x) for x in args.heights.split(",") if x.strip()]
    max_rows = max(heights)
    bs = 16
    per_row = -(-args.ctx // bs)
    num_blocks = -(-(per_row * max_rows) // 1024) * 1024

    from engine import PagedEngine

    print(f"heights {heights}  ctx {args.ctx}  num_blocks {num_blocks}  max_rows {max_rows}")
    t0 = time.perf_counter()
    eng = PagedEngine(args.model, num_blocks=num_blocks, block_size=bs, max_rows=max_rows)
    print(f"载入 {time.perf_counter() - t0:.1f} s")

    # 先把每档的图捕好（捕获耗时不计入任何一步）。
    #   `capture()` 里有 `if self._graphs: return` —— 只认第一次调用，
    #   分多次传尺寸是无效的（第二次起直接返回），没捕到的尺寸会退回
    #   max_rows 行的 eager 路径，一步能慢 5 倍。所以必须一次传全。
    t0 = time.perf_counter()
    eng.capture(tuple(heights))
    got = sorted(eng._graphs)
    print(f"捕获 {len(got)} 张图 {got}  {time.perf_counter() - t0:.1f} s", flush=True)
    missing = [h for h in heights if h not in eng._graphs]
    if missing:
        raise RuntimeError(f"这些行数没捕到图，会退回 eager：{missing}")

    blocks = {h: [[i * per_row + j for j in range(per_row)] for i in range(h)] for h in heights}
    positions = {h: [args.ctx - 1] * h for h in heights}
    toks = {h: [500 + (i % 100) for i in range(h)] for h in heights}

    samples: dict[int, list[float]] = {h: [] for h in heights}
    probes: list[float] = []
    for r in range(args.rounds):
        order = heights if r % 2 == 0 else list(reversed(heights))
        probe = clock_probe()
        probes.append(probe)
        for h in order:
            fn = lambda h=h: eng.decode(list(range(h)), toks[h], positions[h], blocks[h])
            ms = bench(fn, args.iters)
            samples[h].append(ms)
            print(f"  轮 {r} 行 {h:4d}  {ms:8.3f} ms", flush=True)
        print(f"  轮 {r} 探针 {probe:.1f} TFLOP/s", flush=True)

    rows_out = []
    print(f"\n{'行数':>5} {'一步 ms':>9} {'tok/s':>9} {'每行 µs':>8} "
          f"{'TFLOP/s':>8} {'探针 TFLOP/s':>12}")
    for h in heights:
        ms = statistics.median(samples[h])
        thr = h / ms * 1000.0
        tfl = h * FLOP_PER_ROW / (ms / 1000.0) / 1e12
        print(f"{h:5d} {ms:9.3f} {thr:9.1f} {ms * 1000 / h:8.1f} {tfl:8.2f} "
              f"{statistics.median(probes):12.1f}")
        rows_out.append({"rows": h, "step_ms": ms, "tok_s": thr,
                         "us_per_row": ms * 1000 / h, "tflops": tfl,
                         "samples": samples[h]})

    out = HERE / "data" / "step_scale.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"ctx": args.ctx, "probes": probes, "rows": rows_out},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
