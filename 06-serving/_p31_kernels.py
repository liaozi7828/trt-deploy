"""把 decode 一步编出来的 Triton kernel 打出来（配合 TORCH_LOGS=output_code）。

想知道"每层到底有几个 kernel、哪些点算子已经被 inductor 融掉了"，
CUPTI 在本机不可用，但 inductor 会把它生成的 kernel 源码写进日志
（`TORCH_LOGS=output_code`），数 `@triton_heuristics` 的个数就是这张图里
kernel 的种类数，名字里的 `_fused_xxx` 就是融合进来的算子。

用法：
    TORCH_LOGS=output_code python3 _p31_kernels.py --rows 256 2> /tmp/code.log
    grep -c "def triton_" /tmp/code.log
"""
from __future__ import annotations

import argparse


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=384)
    args = ap.parse_args()

    from engine import PagedEngine

    per_row = -(-args.ctx // args.block_size)
    eng = PagedEngine(args.model, num_blocks=per_row * args.rows + 64,
                      block_size=args.block_size, max_rows=args.rows)
    eng.enable_compile_decode()
    eng.capture((args.rows,))
    print(f"  捕获完成：{len(eng.graph_sizes)} 张图，行数 {eng.graph_sizes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
