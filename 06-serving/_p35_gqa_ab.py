"""GQA 共享 attention 的 A/B：同进程、同一时钟，逐轮翻转。

`_p33_compose.py` 量出一步 25.7 ms 里注意力占 **32.3%（8.30 ms）**，而旧 kernel
的 grid 是 `rows × hq` —— 同一行的 7 个 query 头把同一份 K/V 各读一遍。
`_paged_decode_gqa` 把 grid 改成 `rows × hkv`，K/V 每块只读一次。

A/B 的方法与配对基准一致（`profiling/paired_bench.py` 的规矩）：
  - **一个进程**里建两个引擎（一个强制旧 kernel，一个用新 kernel），
    两套引擎同时驻留，交替计时，避免跨进程的时钟漂移；
  - 每个引擎先各跑一次不计时（引擎懒加载要几十秒）；
  - 逐轮翻转顺序，取**每轮比值**的中位数。

用法：
    python3 _p35_gqa_ab.py --model "$M" --rows 256 --rounds 4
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


def build(model: str, rows: int, bs: int, ctx: int, *, gqa: bool):
    import engine as engine_mod

    if not gqa:
        orig = engine_mod.paged_decode

        def forced(q, pool_k, pool_v, block_table, seq, block_size, scale,
                   k_scale=None, v_scale=None):
            return orig(q, pool_k, pool_v, block_table, seq, block_size, scale,
                        k_scale, v_scale, _force_gqa=False)

        engine_mod.paged_decode = forced
    eng = engine_mod.PagedEngine(model, num_blocks=(-(-ctx // bs)) * rows + 64,
                                 block_size=bs, max_rows=rows)
    eng.enable_compile_decode()
    eng.capture((rows,))
    if not gqa:
        engine_mod.paged_decode = orig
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

    old = build(args.model, rows, bs, ctx, gqa=False)
    new = build(args.model, rows, bs, ctx, gqa=True)
    s_old = make_step(old, rows, blocks, positions, toks)
    s_new = make_step(new, rows, blocks, positions, toks)

    # 各自先跑一次：引擎懒加载 + 图热身不计入
    bench(s_old)
    bench(s_new)

    ratios, t_old, t_new = [], [], []
    for r in range(args.rounds):
        if r % 2 == 0:
            a, b = bench(s_old), bench(s_new)
        else:
            b, a = bench(s_new), bench(s_old)
        t_old.append(a)
        t_new.append(b)
        ratios.append(a / b)
        print(f"    第 {r + 1} 轮：旧 {a:7.3f} ms  新 {b:7.3f} ms  "
              f"比值 {a / b:.3f}")

    m_old, m_new = statistics.median(t_old), statistics.median(t_new)
    print(f"\n  旧 kernel（grid rows×hq） {m_old:7.3f} ms  "
          f"{rows / m_old * 1000:7.0f} tok/s")
    print(f"  新 kernel（grid rows×hkv）{m_new:7.3f} ms  "
          f"{rows / m_new * 1000:7.0f} tok/s")
    print(f"  每轮比值中位数 {statistics.median(ratios):.3f}×"
          f"（min {min(ratios):.3f}, max {max(ratios):.3f}）")
    del old, new
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
