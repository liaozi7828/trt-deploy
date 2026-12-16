"""prefill 上 int8 到底是快还是慢：同进程 fp16 vs int8（新配置 keep o/down/k/v, head fp16）。"""
from __future__ import annotations

import argparse
import time

import torch

from engine import PagedEngine
from calib_text import CALIB_LONG


def build(model: str, rows: int, ctx: int, use_int8: bool, alpha: float):
    per_row = -(-(ctx + 8) // 16)
    eng = PagedEngine(model, num_blocks=per_row * rows + 128, block_size=16, max_rows=rows)
    if use_int8:
        sm = eng.calibrate_int8(list(range(1000, 1000 + ctx)), alpha=alpha)
        eng.enable_int8(layers=True, head=False,
                        keep=("o_proj", "down_proj", "k_proj", "v_proj"), smooth=sm)
    return eng


def bench(fn, n=5):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--alpha", type=float, default=0.5)
    args = ap.parse_args()

    rows = 16
    ctx = 1024
    per_row = -(-(ctx + 8) // 16)
    g = torch.Generator().manual_seed(11)
    prompts = [torch.randint(100, 20000, (ctx,), generator=g).tolist() for _ in range(rows)]
    blocks = [[i * per_row + j for j in range(per_row)] for i in range(rows)]

    eng16 = build(args.model, rows, ctx, False, args.alpha)
    eng8 = build(args.model, rows, ctx, True, args.alpha)

    cases = [
        ("prefill_rows 16x64", "rows", 16, 64, 0),
        ("prefill_rows 4x128", "rows", 4, 128, 0),
        ("prefill_rows 16x128", "rows", 16, 128, 0),
        ("prefill_rows 16x256", "rows", 16, 256, 0),
        ("prefill 1x512", "one", 1, 512, 0),
        ("prefill 1x1024", "one", 1, 1024, 0),
    ]
    for name, kind, n, chunk, _ in cases:
        def run(e, kind=kind, n=n, chunk=chunk):
            if kind == "rows":
                e.prefill_rows(list(range(n)), [prompts[i][:chunk] for i in range(n)],
                               [0] * n, blocks[:n])
            else:
                e.prefill(0, prompts[0][:chunk], 0, blocks[0])
        t16 = bench(lambda: run(eng16))
        t8 = bench(lambda: run(eng8))
        print(f"{name:22s}  fp16 {t16:7.2f} ms   int8 {t8:7.2f} ms   int8/fp16 {t8/t16:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
