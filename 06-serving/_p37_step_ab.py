"""一步的 A/B：staging 新实现 vs 旧实现（同一个引擎、同一张图、同一时钟）。

`_p36_stage_ab.py` 只量了 staging 本身（2.694 → 0.234 ms，快 11.5×）。
这里把它放回一步里，看**端到端的每步耗时与吞吐**到底长多少 —— staging 与
replay 是串行的，省下的 host 时间应当原样加到吞吐上。

用户要的口径：改代码前后「同一运行条件下」的对比，所以两个实现必须共用
同一个引擎实例、同一张捕获好的图，只替换 `_stage_many` 这一个方法。
"""
from __future__ import annotations

import argparse
import statistics
import time

import torch

import engine as engine_mod
from _p36_stage_ab import old_stage_many


def bench(fn) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=384)
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()

    rows, bs, ctx = args.rows, args.block_size, args.ctx
    per_row = -(-ctx // bs)
    blocks = [[i * per_row + j for j in range(per_row)] for i in range(rows)]
    seqs = [ctx] * rows
    toks = [500] * rows

    eng = engine_mod.PagedEngine(args.model, num_blocks=rows * per_row + 64,
                                 block_size=bs, max_rows=rows)
    eng.enable_compile_decode()
    eng.capture((rows,))
    graph = eng._graphs[rows]
    new_stage = type(eng)._stage_many.__get__(eng)

    def make(stage_fn):
        eng._stage_many = stage_fn

        def step():
            stage_fn(blocks, seqs, toks, rows, rows)
            graph.replay()

        return step

    step_old = make(old_stage_many.__get__(eng))
    step_new = make(new_stage)
    bench(step_old)
    bench(step_new)

    t_old, t_new, ratios = [], [], []
    for r in range(args.rounds):
        if r % 2 == 0:
            a, b = bench(step_old), bench(step_new)
        else:
            b, a = bench(step_new), bench(step_old)
        t_old.append(a)
        t_new.append(b)
        ratios.append(a / b)
        print(f"    第 {r + 1} 轮：旧 {a:6.2f} ms（{rows / a * 1000:6.0f} tok/s）  "
              f"新 {b:6.2f} ms（{rows / b * 1000:6.0f} tok/s）  比值 {a / b:.3f}")

    m_old, m_new = statistics.median(t_old), statistics.median(t_new)
    print(f"\n  旧 staging：{m_old:6.2f} ms/步  {rows / m_old * 1000:6.0f} tok/s")
    print(f"  新 staging：{m_new:6.2f} ms/步  {rows / m_new * 1000:6.0f} tok/s")
    print(f"  每轮比值中位 {statistics.median(ratios):.3f}×"
          f"（min {min(ratios):.3f}, max {max(ratios):.3f}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
