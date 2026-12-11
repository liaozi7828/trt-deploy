"""int8 把 prefill 拖慢了？两臂同进程交替，只量 `prefill_rows`（无图，eager）。

端到端那次（`_p75 --mode e2e`）decode 一步 13.06 → 11.37 ms，但 tok/s 反而 0.969×，
TTFT p50 664 → 908 ms。这个脚本就查这一件事：批量 prefill 里 int8 到底快还是慢。
"""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from engine import PagedEngine


def build(model: str, rows: int, ctx: int, use_int8: bool, alpha: float):
    per_row = -(-(ctx + 8) // 16)
    eng = PagedEngine(model, num_blocks=per_row * rows + 128, block_size=16, max_rows=rows)
    if use_int8:
        sm = eng.calibrate_int8(list(range(1000, 1000 + ctx)), alpha=alpha)
        eng.enable_int8(layers=True, head=False, keep=("o_proj", "down_proj"), smooth=sm)
    return eng


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    torch.use_deterministic_algorithms(True)
    rows, ctx, chunk = args.rows, args.ctx, args.chunk
    per_row = -(-(ctx + 8) // 16)
    g = torch.Generator().manual_seed(11)
    prompts = [torch.randint(100, 20000, (ctx,), generator=g).tolist() for _ in range(rows)]
    blocks = [[i * per_row + j for j in range(per_row)] for i in range(rows)]
    chunks = [prompts[i][:chunk] for i in range(rows)]
    starts = [0] * rows

    eng16 = build(args.model, rows, ctx, False, args.alpha)
    eng8 = build(args.model, rows, ctx, True, args.alpha)
    for tag, e in (("fp16", eng16), ("int8", eng8)):
        e.prefill_rows(list(range(rows)), chunks, starts, blocks)   # 预热

    res = {"fp16": [], "int8": []}
    for r in range(args.rounds):
        order = (("fp16", eng16), ("int8", eng8)) if r % 2 == 0 else (("int8", eng8), ("fp16", eng16))
        for tag, e in order:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            e.prefill_rows(list(range(rows)), chunks, starts, blocks)
            torch.cuda.synchronize()
            res[tag].append((time.perf_counter() - t0) * 1000.0)

    m16 = sorted(res["fp16"])[len(res["fp16"]) // 2]
    m8 = sorted(res["int8"])[len(res["int8"]) // 2]
    print(f"prefill_rows {rows} 行 × {chunk} token（ctx {ctx}）")
    print(f"  fp16 {m16:7.2f} ms  {res['fp16']}")
    print(f"  int8 {m8:7.2f} ms  {res['int8']}")
    print(f"  int8 / fp16 = {m8 / m16:.3f}×（每行 {m16 / rows:.2f} → {m8 / rows:.2f} ms）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
