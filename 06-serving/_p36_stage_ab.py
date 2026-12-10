"""staging 改写前后的 A/B：同一个进程、同一份数据，只替换 `_stage_many` 的实现。

`_p33_compose.py` 量出 staging 占一步的 **14.1%（3.634 ms）**，根因是每行
5 次 ATen 派发（`fill_` / 索引赋值 / 3 个标量写）。改写版直接写 pinned 内存的
numpy 视图，并把"每行块数相同"的常见情形整片 reshape 写回。

这个脚本把旧实现原样保留在这里，两边交替各跑 `--rounds` 轮，比较 **host 时间**
（与 GPU 时钟无关，所以跨运行也可比，但仍用配对协议取比值）。
"""
from __future__ import annotations

import argparse
import statistics
import time

import numpy as np
import torch

import engine as engine_mod


def old_stage_many(self, blocks_list, seqs, toks, n, pad):
    """改写前的实现，原样保留（作为 A/B 的对照）。"""
    bt, sc = self._bt_cpu, self._sc_cpu
    for i in range(pad):
        if i < n:
            blocks, seq, tok = blocks_list[i], int(seqs[i]), int(toks[i])
        else:
            blocks, seq, tok = [self.scratch_block], 1, 0
        if not blocks:
            raise ValueError(f"第 {i} 行的块表为空")
        need = -(-seq // self.block_size)
        if need > len(blocks):
            raise ValueError(f"第 {i} 行 seq={seq} 需要 {need} 块")
        bt[i].fill_(self.scratch_block)
        bt[i, :len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
        sc[0, i] = seq
        sc[1, i] = tok
        sc[2, i] = seq - 1
    self.block_table[:pad].copy_(bt[:pad], non_blocking=True)
    self.seq[:pad].copy_(sc[0, :pad], non_blocking=True)
    self.ids[:pad, 0].copy_(sc[1, :pad], non_blocking=True)
    self.pos[:pad, 0].copy_(sc[2, :pad], non_blocking=True)


def time_it(fn, rounds: int = 200) -> float:
    best = float("inf")
    for _ in range(rounds):
        t0 = time.perf_counter()
        fn()
        best = min(best, (time.perf_counter() - t0) * 1000.0)
    return best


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
    new_fn = type(eng)._stage_many
    old_fn = old_stage_many

    # 正确性：两种实现写出来的主机暂存必须逐位相同
    old_fn(eng, blocks, seqs, toks, rows, rows)
    bt_old = eng._bt_np.copy()
    sc_old = eng._sc_np.copy()
    new_fn(eng, blocks, seqs, toks, rows, rows)
    if not np.array_equal(bt_old, eng._bt_np):
        raise SystemExit("块表不一致")
    if not np.array_equal(sc_old, eng._sc_np):
        raise SystemExit("seq/tok/pos 不一致")
    print(f"  正确性：两种实现写出的主机暂存逐位相同"
          f"（块表 {bt_old.shape}，seq/tok/pos {sc_old.shape}）")

    old_ms, new_ms = [], []
    for r in range(args.rounds):
        if r % 2 == 0:
            a = time_it(lambda: old_fn(eng, blocks, seqs, toks, rows, rows))
            b = time_it(lambda: new_fn(eng, blocks, seqs, toks, rows, rows))
        else:
            b = time_it(lambda: new_fn(eng, blocks, seqs, toks, rows, rows))
            a = time_it(lambda: old_fn(eng, blocks, seqs, toks, rows, rows))
        old_ms.append(a)
        new_ms.append(b)
        print(f"    第 {r + 1} 轮：旧 {a:6.3f} ms  新 {b:6.3f} ms  "
              f"快 {a / b:.2f}×")

    print(f"\n  旧 {statistics.median(old_ms):6.3f} ms  "
          f"新 {statistics.median(new_ms):6.3f} ms  "
          f"中位快 {statistics.median(old_ms) / statistics.median(new_ms):.2f}×")
    print(f"  一步 {rows} 行里省下 "
          f"{statistics.median(old_ms) - statistics.median(new_ms):.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
