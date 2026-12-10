"""批量 prefill：一次前向喂多行，看能省多少。

为什么盯 prefill：`_p15_step_split.py` 实测一次 prefill 约 56.7 ms、48 条请求
串行 prefill ≈ 2.7 s，占整段墙钟一半以上；而 decode 一步（16 行）只要 5.7 ms。
`_p16_batch_sweep.py` 把 decode 行数从 16 拉到 48 只换来更慢的吞吐，因为
墙钟的大头从一开始就不在 decode 上。

这个脚本只做两件事：
  1. **正确性**：同一批 prompt 分别用"逐条 prefill"和"一次 prefill_rows"跑，
     比较最后位置的 argmax token（引擎路径不是逐位可复现，所以记一致数，
     不做"必须全等"的断言）；
  2. **成本**：同一进程内交替 5 轮、取中位，比较 R 次前向 vs 1 次前向的墙钟。

口径与真实负载一致：prompt 256、前 192 命中前缀缓存（库里只算一次），
每个新请求真正要算的是位置 192 起的 64 个 token。

用法：
    $HOME/.venvs/torch/bin/python _p17_prefill_batch.py --model <snapshot>
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch

OUT_DIR = Path(__file__).resolve().parent / "data"
PREFIX_LEN = 192
CHUNK_LEN = 64


def make_tokens(rows: int, seed: int = 11) -> tuple[list[int], list[list[int]]]:
    rng = random.Random(seed)
    prefix = [rng.randrange(1, 30000) for _ in range(PREFIX_LEN)]
    chunks = [[rng.randrange(1, 30000) for _ in range(CHUNK_LEN)]
              for _ in range(rows)]
    return prefix, chunks


def alloc_rows(alloc, rows: int, blocks_per_row: int) -> list[list[int]]:
    return [alloc.alloc(blocks_per_row) for _ in range(rows)]


def timed(fn, iters: int = 5) -> float:
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", default="4,8,16")
    ap.add_argument("--num-blocks", type=int, default=1024)
    ap.add_argument("--out", default=str(OUT_DIR / "prefill_batch.json"))
    args = ap.parse_args()

    from blocks import BlockAllocator
    from engine import PagedEngine

    rows_list = [int(x) for x in args.rows.split(",")]
    alloc = BlockAllocator(args.num_blocks, 16)
    eng = PagedEngine(args.model, num_blocks=args.num_blocks, block_size=16,
                      max_rows=max(rows_list))
    prefix, chunks = make_tokens(max(rows_list))
    prefix_blocks = alloc.alloc(PREFIX_LEN // 16)
    # 前缀只算一次，写在共享块里 —— 与"前缀缓存命中"完全同一条路径。
    eng.prefill(-1, prefix, 0, prefix_blocks)

    report: dict[str, object] = {"prefix_len": PREFIX_LEN, "chunk_len": CHUNK_LEN,
                                 "rows": {}}
    for rows in rows_list:
        own = alloc_rows(alloc, rows, CHUNK_LEN // 16)
        blocks = [prefix_blocks + b for b in own]
        chunks_r = chunks[:rows]

        def single() -> list[int]:
            return [eng.prefill(r, chunks_r[r], PREFIX_LEN, blocks[r])
                    for r in range(rows)]

        def batched() -> dict[int, int]:
            return eng.prefill_rows(list(range(rows)), chunks_r,
                                    [PREFIX_LEN] * rows, blocks)

        tok_single = single()
        tok_batch = [batched()[r] for r in range(rows)]
        same = sum(1 for a, b in zip(tok_single, tok_batch) if a == b)

        ms_single = timed(single)
        ms_batch = timed(batched)
        per_row_single = ms_single / rows
        per_row_batch = ms_batch / rows
        print(f"rows={rows:2d}  逐条 {ms_single:7.2f} ms ({per_row_single:6.2f}/行)  "
              f"合批 {ms_batch:7.2f} ms ({per_row_batch:6.2f}/行)  "
              f"加速 {ms_single / ms_batch:5.2f}×  token 一致 {same}/{rows}")
        report["rows"][str(rows)] = {
            "ms_single": round(ms_single, 3),
            "ms_batch": round(ms_batch, 3),
            "per_row_single": round(per_row_single, 3),
            "per_row_batch": round(per_row_batch, 3),
            "speedup": round(ms_single / ms_batch, 3),
            "tokens_same": same,
            "tokens_single": tok_single,
            "tokens_batch": tok_batch,
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写出 {out}")


if __name__ == "__main__":
    main()
