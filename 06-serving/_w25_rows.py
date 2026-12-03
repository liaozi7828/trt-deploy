"""_w25_rows.py —— decode 一步的 2×2：eager/graph × 1 行/16 行。

为什么要单独量这一个 2×2：README 里要回答两个常被追问的问题。
  ① "CUDA Graph 到底省了多少？" —— 必须同进程、同模型、同批大小对比，
     跨运行比会得到 30% 以上的假差异（p5 踩过）。
  ② "为什么要按 max_rows 补零？图里空槽位不花钱吗？" —— 用 1 行 vs 16 行
     的 graph 步时间直接给出代价，不靠猜。

图的 batch 维在捕获时定死。这个脚本为了把形状钉死，直接建 `max_rows=1` 与
`max_rows=N` 两个引擎各测一档（而不是靠引擎内部的路由），所以它量的是
"一张图通吃"的老行为；多尺寸捕获（1/2/4/8/16 各一张）的收益见 `_w25b_multisize.py`。

用法：
  ~/.venvs/torch/bin/python _w25_rows.py --model "$M" [--rows 16] [--steps 20]
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch
from transformers import AutoTokenizer

import engine as E

PROMPT = "请用一句话介绍你自己。"


def decode_step_ms(eng, blocks: list[list[int]], toks: list[int], pos: int,
                   steps: int = 20) -> float:
    """连续 steps 步 decode 的单步中位墙钟（每步一次 sync）。"""
    rids = list(range(len(blocks)))
    eng.decode(rids, toks, [pos] * len(rids), blocks)
    torch.cuda.synchronize()
    ts = []
    for _ in range(steps):
        t0 = time.perf_counter()
        out = eng.decode(rids, toks, [pos] * len(rids), blocks)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
        toks = [out[r] for r in rids]
        pos += 1
    return statistics.median(ts)


def warm(eng, ids: list[int], n_rows: int, block_size: int,
         steps: int) -> tuple[list[list[int]], list[int], int]:
    """把 n_rows 行都 prefill 好，返回 (每行的块表, 每行最后一个 token, 下一位置)。

    块要按**整个计时过程**的需求预留：prompt 6 token 只占 1 块，但接下来要 decode
    20 步，第 11 步就会写满第 1 块、第 12 步需要第 2 块。少算是这里最容易踩的坑
    （第一版只按 prompt 长度算，跑 10 步就报 "需要 2 块，只给了 1 块"）。
    """
    need = (len(ids) + steps + block_size) // block_size + 1
    blocks, toks = [], []
    for r in range(n_rows):
        # 这个脚本绕过调度器直接调引擎，所以自己发块：第 r 行占 [r*need, (r+1)*need)。
        # 每个引擎都是新建的（池子干净），所以这里的块号不会和别的行冲突。
        bl = list(range(r * need, (r + 1) * need))
        toks.append(eng.prefill(r, ids, 0, bl))
        blocks.append(bl)
    return blocks, toks, len(ids)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=16, help="大档的行数（要 <= 引擎 max_rows）")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--num-blocks", type=int, default=256)
    ap.add_argument("--block-size", type=int, default=16)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok(PROMPT, return_tensors=None)["input_ids"]
    need = (len(ids) + args.steps + args.block_size) // args.block_size + 1
    if args.num_blocks < need * args.rows * 2:
        print(f"块不够：{args.rows} 行 × {need} 块 × 2 档 > {args.num_blocks}")
        return 2

    print(f"prompt {len(ids)} token · 每行 {need} 块 · 大档 {args.rows} 行")

    res: dict[tuple[str, int], float] = {}
    for mode in ("eager", "graph"):
        for n in (1, args.rows):
            eng = E.PagedEngine(args.model, num_blocks=args.num_blocks,
                                block_size=args.block_size, max_rows=n)
            if mode == "graph":
                eng.capture()
            blocks, toks, pos = warm(eng, ids, n, args.block_size, args.steps)
            ms = decode_step_ms(eng, blocks, toks, pos, steps=args.steps)
            res[(mode, n)] = ms
            print(f"  {mode:5s} · {n:2d} 行 · 一步 {ms:7.3f} ms · "
                  f"每 token {ms / n:6.3f} ms · {n * 1000 / ms:7.1f} tok/s")
            del eng
            torch.cuda.empty_cache()

    print("\n=== 三笔账 ===")
    g1 = res[("eager", 1)] / res[("graph", 1)]
    print(f"  图对单行的作用（消 CPU 派发）：{res[('eager', 1)]:.3f} → "
          f"{res[('graph', 1)]:.3f} ms = {g1:.2f}×")
    gr = res[("graph", args.rows)] / res[("graph", 1)]
    print(f"  图里空槽位的代价：1 行 {res[('graph', 1)]:.3f} → "
          f"{args.rows} 行 {res[('graph', args.rows)]:.3f} ms = {gr:.2f}× "
          f"（{args.rows} 行分摊后每 token {res[('graph', args.rows)] / args.rows:.3f} ms）")
    ga = res[("eager", args.rows)] / res[("graph", args.rows)]
    print(f"  大档（{args.rows} 行）图上图下的差距：{res[('eager', args.rows)]:.3f} → "
          f"{res[('graph', args.rows)]:.3f} ms = {ga:.2f}×")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
