"""_w25b_multisize.py —— 多尺寸图的收益：单张 16 行图 vs 1/2/4/8/16 各一张。

背景（为什么加这个功能）：图的行数是**形状**，捕获时定死。只捕获一张 max_rows
的图，1 行也要算满 max_rows 行 —— 补零的行照样占 GEMM 的行、照样要跑完整套算子。
与 vLLM 同卡对比时发现它启动日志里有
    Capturing CUDA graphs (decode, FULL): 5/5
也就是 5 张不同批量的图；照做，再用**同进程交替测量**量出差别。

口径（这是本脚本最关键的部分）：
  · 两个引擎同时存活（单尺寸图 / 多尺寸图），**交替**测量，每档 3 轮取中位；
  · 每轮 10 步、每步一次 sync；
  · 不跨进程、不"先测完 A 再测 B" —— 那样会把显存抖动和时钟漂移算进差值
    （第一版就是这样，16 行的同一个图竟然测出 9.00 vs 9.88 的 10% 差）。

用法：
  ~/.venvs/torch/bin/python _w25b_multisize.py --model "$M"
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch
from transformers import AutoTokenizer

import engine as E

PROMPT = "请用一句话介绍你自己。"
ROWS = (1, 2, 3, 4, 8, 16)


def decode_step_ms(eng, blocks, toks, pos: int, steps: int = 10) -> float:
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


def warm(eng, ids, n_rows: int, block_size: int, steps: int):
    """n_rows 行各 prefill 一段，返回 (块表, 最后一个 token, 起点位置)。"""
    need = (len(ids) + steps + block_size) // block_size + 1
    blocks, toks = [], []
    for r in range(n_rows):
        bl = list(range(r * need, (r + 1) * need))
        toks.append(eng.prefill(r, ids, 0, bl))
        blocks.append(bl)
    return blocks, toks, len(ids)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--num-blocks", type=int, default=512)
    ap.add_argument("--block-size", type=int, default=16)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok(PROMPT, return_tensors=None)["input_ids"]
    need = (len(ids) + args.steps + args.block_size) // args.block_size + 1
    if args.num_blocks < need * max(ROWS) * 2:
        print(f"块不够：{max(ROWS)} 行 × {need} 块 × 2 个引擎 > {args.num_blocks}")
        return 2
    print(f"prompt {len(ids)} token · 每行 {need} 块 · 档位 {ROWS} · "
          f"每档 {args.rounds} 轮 × {args.steps} 步，交替测量")

    engs = {}
    for tag, sizes in (("single", (max(ROWS),)), ("multi", None)):
        e = E.PagedEngine(args.model, num_blocks=args.num_blocks,
                          block_size=args.block_size, max_rows=max(ROWS))
        e.capture(sizes=sizes)
        print(f"[{tag}] 捕获的行数 {list(e.graph_sizes)}")
        engs[tag] = e

    res: dict[tuple[str, int], list[float]] = {}
    for n in ROWS:
        data = {t: warm(engs[t], ids, n, args.block_size, args.steps) for t in engs}
        for r in range(args.rounds):
            for tag in ("single", "multi"):      # 交替：单 → 多 → 单 → 多
                blocks, toks, pos = data[tag]
                ms = decode_step_ms(engs[tag], blocks, toks, pos, steps=args.steps)
                res.setdefault((tag, n), []).append(ms)
        s = statistics.median(res[("single", n)])
        m = statistics.median(res[("multi", n)])
        print(f"  {n:2d} 行 · 单尺寸 {s:7.3f} ms · 多尺寸 {m:7.3f} ms · "
              f"{s / m:5.2f}× · 多尺寸每 token {m / n:6.3f} ms"
              f" · 单尺寸每 token {s / n:6.3f} ms")

    print("\n=== 汇总 ===")
    for n in ROWS:
        s = statistics.median(res[("single", n)])
        m = statistics.median(res[("multi", n)])
        print(f"  {n:2d} 行：{s:6.2f} → {m:6.2f} ms = {s / m:.2f}×")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
