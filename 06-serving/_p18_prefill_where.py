"""prefill 的 126 ms 花在哪：把 Triton attention kernel 单独拎出来量。

`_p17_prefill_batch.py` 实测 16 行 × 64 token 的批量 prefill 共 125.9 ms，
而这份算术的下限（2 × 494M × 1024 token ÷ 33.7 TFLOP/s）只有约 31 ms。
差的那 90 多毫秒要么在 attention kernel，要么在每层写池/派发。

这个脚本只量三件事（同一进程、同一批张量）：
  1. `engine.prefill_rows`（16 行 × 64）总时间；
  2. 单独调 24 次 `paged_prefill`（真实 q 形状 (16,14,64,64)）的总时间；
  3. 单独写 24 层 KV（`write_tokens`）的总时间。
2 和 3 相加若接近 1，说明 GEMM 之外的开销全在分页这一层；若远小于 1，
说明大头在 MLP/投影的 eager 派发上，该去 compile 而不是改 kernel。

用法：
    $HOME/.venvs/torch/bin/python _p18_prefill_where.py --model <snapshot>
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
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--num-blocks", type=int, default=1024)
    ap.add_argument("--out", default=str(OUT_DIR / "prefill_where.json"))
    args = ap.parse_args()

    from blocks import BlockAllocator
    from engine import PagedEngine
    from paged_attn import paged_prefill, write_tokens

    rows, T = args.rows, args.tokens
    alloc = BlockAllocator(args.num_blocks, 16)
    eng = PagedEngine(args.model, num_blocks=args.num_blocks, block_size=16,
                      max_rows=rows)
    rng = random.Random(3)
    prefix = [rng.randrange(1, 30000) for _ in range(192)]
    chunks = [[rng.randrange(1, 30000) for _ in range(T)] for _ in range(rows)]
    pre_blocks = alloc.alloc(12)
    own = [alloc.alloc(T // 16) for _ in range(rows)]
    blocks = [pre_blocks + b for b in own]
    eng.prefill(-1, prefix, 0, pre_blocks)

    total = timed(lambda: eng.prefill_rows(list(range(rows)), chunks,
                                           [192] * rows, blocks))

    # --- 2) 单独的 attention kernel：24 层、真实形状 ---
    hq, hkv, d = eng.model.config.num_attention_heads, \
        eng.model.config.num_key_value_heads, \
        eng.model.config.hidden_size // eng.model.config.num_attention_heads
    q = torch.randn(rows, hq, T, d, dtype=torch.float16, device=eng.device)
    pos0 = torch.full((rows,), 192, dtype=torch.int32, device=eng.device)
    length = pos0 + T
    eng._stage_row(0, blocks[0], 192 + T, tok=0)
    for r in range(rows):
        eng._stage_row(r, blocks[r], 192 + T, tok=0)

    def attn_once(li: int) -> None:
        paged_prefill(q, eng.pool_k[li], eng.pool_v[li], eng.block_table,
                      pos0, length, eng.block_size, eng.scale)

    def attn_all() -> None:
        for li in range(len(eng.pool_k)):
            attn_once(li)

    ms_attn = timed(attn_all)

    # --- 3) 单独写池：24 层 × rows 行 ---
    k = torch.randn(rows, T, hkv, d, dtype=torch.float16, device=eng.device)
    v = torch.randn(rows, T, hkv, d, dtype=torch.float16, device=eng.device)

    def write_all() -> None:
        for li in range(len(eng.pool_k)):
            for r in range(rows):
                write_tokens(eng.pool_k[li], eng.pool_v[li], eng.block_table, r,
                             192, k[r], v[r], eng.block_size)

    ms_write = timed(write_all)

    # --- 3b) 一次写完所有行（引擎里现在用的写法） ---
    posn = pos0.long()[:, None] + torch.arange(T, device=eng.device)[None, :]
    blk_idx = eng.block_table[:rows].gather(1, posn // eng.block_size).long()
    off_idx = posn % eng.block_size

    def write_all_vec() -> None:
        for li in range(len(eng.pool_k)):
            eng.pool_k[li][blk_idx, off_idx] = k
            eng.pool_v[li][blk_idx, off_idx] = v

    ms_write_vec = timed(write_all_vec)

    # --- 4) 单层 GEMM 的参照：整模型 24 层、同形状（走 HF 原生注意力，无分页） ---
    ids = torch.tensor(chunks, dtype=torch.long, device=eng.device)
    pos = torch.arange(192, 192 + T, dtype=torch.long,
                       device=eng.device).view(1, T).expand(rows, T)

    def hf_forward() -> None:
        with torch.no_grad():
            eng.model(input_ids=ids, position_ids=pos, use_cache=False,
                      return_dict=True)

    eng.unpatch()
    try:
        ms_hf = timed(hf_forward)
    finally:
        eng.patch()

    report = {
        "rows": rows, "tokens": T,
        "ms_total": round(total, 3),
        "ms_attn_only": round(ms_attn, 3),
        "ms_write_only": round(ms_write, 3),
        "ms_write_vec": round(ms_write_vec, 3),
        "ms_hf_dense": round(ms_hf, 3),
        "attn_share": round(ms_attn / total, 3),
        "write_share": round(ms_write / total, 3),
        "write_vec_share": round(ms_write_vec / total, 3),
        "gemm_floor_ms": round(2 * 0.494e9 * rows * T / 33.7e12 * 1000, 3),
    }
    print(f"批量 prefill {rows}×{T}：总 {total:.1f} ms ｜ "
          f"只跑 24 层 attention kernel {ms_attn:.1f} ms（{report['attn_share']:.0%}）｜ "
          f"逐行写 24 层 KV {ms_write:.1f} ms（{report['write_share']:.0%}）｜ "
          f"一次写完 {ms_write_vec:.1f} ms（{report['write_vec_share']:.0%}）｜ "
          f"HF 原生（不写池）{ms_hf:.1f} ms ｜ 算术下限约 "
          f"{report['gemm_floor_ms']:.1f} ms")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写出 {out}")


if __name__ == "__main__":
    main()
