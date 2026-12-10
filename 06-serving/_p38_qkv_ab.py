"""q/k/v 三次 GEMM 合并成一次：同进程 A/B（`PagedEngine(fuse_qkv=...)`）。

病根：k、v 的输出宽度只有 128（N=128），cuBLAS 在 M=256 的瘦矩阵上只能用到
一小部分 SM（`_p25_shape.py`：N=128 的效率约是 N=2048 的 18%）。三次调用里
q 是 896、k/v 各 128，合并成一次 N=1152 之后只有一次 kernel。

正确性由 `QKV_FUSED=1 _selftest_kernel.py --model` 负责（断言"真模型 token 与
HF 逐位一致"）；这个脚本只量速度：两个引擎（关/开）、同一张图、逐轮翻转。
"""
from __future__ import annotations

import argparse
import statistics
import time

import torch


def bench(fn) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0


def build(model: str, rows: int, bs: int, ctx: int, *, fuse: bool):
    import engine as engine_mod
    eng = engine_mod.PagedEngine(model, num_blocks=(-(-ctx // bs)) * rows + 64,
                                 block_size=bs, max_rows=rows, fuse_qkv=fuse)
    eng.enable_compile_decode()
    eng.capture((rows,))
    return eng


def make_step(eng, rows: int, blocks, positions, toks):
    g = eng._graphs[rows]

    def step():
        eng._stage_many(blocks, positions, toks, rows, rows)
        g.replay()

    return step


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=384)
    ap.add_argument("--rounds", type=int, default=4)
    args = ap.parse_args()

    bs, rows, ctx = args.block_size, args.rows, args.ctx
    per_row = -(-ctx // bs)
    blocks = [[i * per_row + j for j in range(per_row)] for i in range(rows)]
    positions = [ctx - 1] * rows
    toks = [500] * rows

    off = build(args.model, rows, bs, ctx, fuse=False)
    on = build(args.model, rows, bs, ctx, fuse=True)
    s_off = make_step(off, rows, blocks, positions, toks)
    s_on = make_step(on, rows, blocks, positions, toks)

    # 正确性不在这里判：合并前后是同一条数学式子，只是 GEMM 的形状不同，
    #   logits 会有 1e-4 级差异、不能按"逐位"比。真正的判据是
    #       QKV_FUSED=1 python _selftest_kernel.py --model "$M"
    #   里那节"真模型 token 与 HF 逐位一致"。
    bench(s_off)
    bench(s_on)

    ratios, t_off, t_on = [], [], []
    for r in range(args.rounds):
        if r % 2 == 0:
            a, b = bench(s_off), bench(s_on)
        else:
            b, a = bench(s_on), bench(s_off)
        t_off.append(a)
        t_on.append(b)
        ratios.append(a / b)
        print(f"    第 {r + 1} 轮：三次 GEMM {a:6.2f} ms（{rows / a * 1000:6.0f} tok/s）  "
              f"合并 {b:6.2f} ms（{rows / b * 1000:6.0f} tok/s）  比值 {a / b:.3f}")

    m_off, m_on = statistics.median(t_off), statistics.median(t_on)
    print(f"\n  q/k/v 三次 GEMM：{m_off:6.2f} ms/步  {rows / m_off * 1000:6.0f} tok/s")
    print(f"  合并成一次 GEMM：{m_on:6.2f} ms/步  {rows / m_on * 1000:6.0f} tok/s")
    print(f"  每轮比值中位 {statistics.median(ratios):.3f}×"
          f"（min {min(ratios):.3f}, max {max(ratios):.3f}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
