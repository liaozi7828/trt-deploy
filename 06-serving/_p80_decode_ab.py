"""同进程、同一张图，fp16 vs int8 的 decode 一步：staging + replay + tolist。

`_p75 --mode e2e` 里 decode 步中位 13.06 → 11.37 ms，但端到端 tok/s 反而 0.969×；
这个脚本只回答一件事：**decode 一步本身**到底快了多少（把调度排除掉）。
"""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from engine import PagedEngine

ROWS_SIZES = (16, 64, 128, 192, 256)


def build(model: str, rows: int, ctx: int, use_int8: bool, alpha: float,
          keep: tuple[str, ...] = ("o_proj", "down_proj"), head_fp16: bool = True):
    per_row = -(-(ctx + 8) // 16)
    eng = PagedEngine(model, num_blocks=per_row * rows + 128, block_size=16, max_rows=rows)
    if use_int8:
        sm = eng.calibrate_int8(list(range(1000, 1000 + ctx)), alpha=alpha)
        eng.enable_int8(layers=True, head=not head_fp16, keep=keep, smooth=sm)
    eng.enable_compile_decode()
    eng.capture(ROWS_SIZES)
    return eng


def bench_step(e, n: int, ctx: int, iters: int = 20) -> float:
    per_row = -(-(ctx + 8) // 16)
    blocks = [[i * per_row + j for j in range(per_row)] for i in range(n)]
    toks = [100] * n
    pos = [ctx] * n
    for _ in range(5):
        e.decode(list(range(n)), toks, pos, blocks)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        e.decode(list(range(n)), toks, pos, blocks)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctx", type=int, default=384)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--rows", default="128,192,256")
    ap.add_argument("--keep", default="o_proj,down_proj")
    ap.add_argument("--head-int8", action="store_true",
                    help="连 head 也量化（默认 head 留 fp16，与 §0.11 采纳配置一致）")
    args = ap.parse_args()

    sizes = tuple(int(s) for s in args.rows.split(","))
    max_rows = max(sizes)
    keep = tuple(s for s in args.keep.split(",") if s)
    torch.use_deterministic_algorithms(False)
    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.cache_size_limit = 64

    head_fp16 = not args.head_int8
    eng16 = build(args.model, max_rows, args.ctx, False, args.alpha)
    eng8 = build(args.model, max_rows, args.ctx, True, args.alpha, keep, head_fp16)
    print(f"int8 keep={','.join(keep)} head={'fp16' if head_fp16 else 'int8'}")
    print(f"{'行数':>5} {'fp16 ms':>9} {'int8 ms':>9} {'int8/fp16':>10}")
    for n in sizes:
        a = bench_step(eng16, n, args.ctx)
        b = bench_step(eng8, n, args.ctx)
        a2 = bench_step(eng16, n, args.ctx)
        print(f"{n:>5} {a:9.3f} {b:9.3f} {b / a:10.3f}   （fp16 复测 {a2:.3f}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
