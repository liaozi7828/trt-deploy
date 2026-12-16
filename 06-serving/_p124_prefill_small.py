"""_p124_prefill_small.py —— 真实负载里 int8 prefill 反而慢 9%：把 chunk 缩小到真实负载的形状对拍。

`_p122_prefill_ab.py` 只测了 16×64 / 4×128 / 16×128 / 16×256 / 1×512 / 1×1024 这些大块；
真实负载 qps=32 下每个 prefill 调用只有**一行、~200 token**（33.98 tok/行，前缀命中后）。
这里补上 1×64 … 1×320 与 2/4/8/16 行的小块，同一进程两台引擎（fp16 / int8 新配置）对拍。

    python _p124_prefill_small.py --model "$M"
"""
from __future__ import annotations

import argparse
import time

import torch

from engine import PagedEngine
from calib_text import CALIB_LONG


def build(model: str, rows: int, ctx: int, use_int8: bool) -> PagedEngine:
    per_row = -(-(ctx + 8) // 16)
    eng = PagedEngine(model, num_blocks=per_row * rows + 128,
                      block_size=16, max_rows=rows)
    if use_int8:
        toks = eng.tokenizer(CALIB_LONG, add_special_tokens=False)["input_ids"]
        sm = eng.calibrate_int8(toks, alpha=0.5)
        eng.enable_int8(layers=True, head=False,
                        keep=("o_proj", "down_proj", "k_proj", "v_proj"),
                        smooth=sm)
    return eng


def bench(fn, n: int = 7) -> float:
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
    args = ap.parse_args()

    rows, ctx = 16, 512
    per_row = -(-(ctx + 8) // 16)
    g = torch.Generator().manual_seed(11)
    prompts = [torch.randint(100, 20000, (ctx,), generator=g).tolist()
               for _ in range(rows)]
    blocks = [[i * per_row + j for j in range(per_row)] for i in range(rows)]

    eng16 = build(args.model, rows, ctx, False)
    eng8 = build(args.model, rows, ctx, True)

    cases = [
        ("prefill 1x64", "one", 1, 64),
        ("prefill 1x128", "one", 1, 128),
        ("prefill 1x192", "one", 1, 192),
        ("prefill 1x256", "one", 1, 256),
        ("prefill 1x320", "one", 1, 320),
        ("prefill 1x512", "one", 1, 512),
        ("prefill_rows 2x128", "rows", 2, 128),
        ("prefill_rows 4x128", "rows", 4, 128),
        ("prefill_rows 8x64", "rows", 8, 64),
        ("prefill_rows 16x64", "rows", 16, 64),
    ]
    print(f"{'case':22s} {'fp16 ms':>9s} {'int8 ms':>9s} {'int8/fp16':>10s}")
    for name, kind, n, chunk in cases:
        def run(e, kind=kind, n=n, chunk=chunk):
            if kind == "rows":
                e.prefill_rows(list(range(n)),
                               [prompts[i][:chunk] for i in range(n)],
                               [0] * n, blocks[:n])
            else:
                e.prefill(0, prompts[0][:chunk], 0, blocks[0])

        t16 = bench(lambda: run(eng16))
        t8 = bench(lambda: run(eng8))
        print(f"{name:22s} {t16:9.2f} {t8:9.2f} {t8 / t16:10.3f}   "
              f"int8 快 {t16 / t8:.2f}x", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
