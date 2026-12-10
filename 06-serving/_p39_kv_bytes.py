"""int8 KV 值不值得做：量"注意力时间 vs 每步搬的字节"。

同一个 shape（行数、头数、上下文长度都相同），只换池子的精度：
  · fp16 + GQA 共享 kernel（当前默认路径）
  · fp16 + 旧 kernel（每行每头一个 program，用来分离"共享"的收益）
  · int8 + per-channel scale（现成的 `_paged_decode_q8`，没有 GQA 版）

判据不是"显存占多少"，而是"一次 decode 要搬多少字节、搬这些字节花多久"。
字节数按 `rows × ctx × hkv × d × 2(K,V) × 元素宽度` 算。

输出：reports/evidence 不放，直接打印，同时存 data/kv_bytes.json。
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from paged_attn import paged_decode   # noqa: E402

ROWS = 192
HQ, HKV, D, BS = 14, 2, 64, 16
CTXS = (128, 256, 384, 512)
REPEATS = 20


def build(ctx: int, dtype: torch.dtype):
    nb_per_row = (ctx + BS - 1) // BS
    nb = ROWS * nb_per_row
    dev = "cuda"
    if dtype == torch.int8:
        k = torch.randint(-127, 128, (nb, BS, HKV, D), device=dev, dtype=torch.int8)
        v = torch.randint(-127, 128, (nb, BS, HKV, D), device=dev, dtype=torch.int8)
        ks = torch.full((HKV, D), 0.05, device=dev, dtype=torch.float32)
        vs = torch.full((HKV, D), 0.05, device=dev, dtype=torch.float32)
    else:
        k = torch.randn(nb, BS, HKV, D, device=dev, dtype=torch.float16) * 0.1
        v = torch.randn(nb, BS, HKV, D, device=dev, dtype=torch.float16) * 0.1
        ks = vs = None
    bt = torch.arange(nb, device=dev, dtype=torch.int32).reshape(ROWS, nb_per_row)
    seq = torch.full((ROWS,), ctx, device=dev, dtype=torch.int32)
    q = torch.randn(ROWS, HQ, D, device=dev, dtype=torch.float16) * 0.1
    return k, v, ks, vs, bt, seq, q


def timeit(fn, repeats: int = REPEATS) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        samples.append(s.elapsed_time(e))
    return statistics.median(samples)


def main() -> int:
    # 先把时钟踩上来：空载时这张卡会掉到 457 MHz，冷跑的数字没意义。
    burn = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 1.5:
        burn @ burn
    torch.cuda.synchronize()

    rows_out = []
    for ctx in CTXS:
        k16, v16, _, _, bt, seq, q = build(ctx, torch.float16)
        k8, v8, ks8, vs8, _, _, _ = build(ctx, torch.int8)
        scale = 1.0 / (D ** 0.5)

        r16 = timeit(lambda: paged_decode(q, k16, v16, bt, seq, BS, scale, _force_gqa=False))
        r16g = timeit(lambda: paged_decode(q, k16, v16, bt, seq, BS, scale, _force_gqa=True))
        r8 = timeit(lambda: paged_decode(q, k8, v8, bt, seq, BS, scale, k_scale=ks8, v_scale=vs8))
        row = {
            "ctx": ctx,
            "rows": ROWS,
            "fp16_ms": r16, "fp16_gqa_ms": r16g, "int8_ms": r8,
            "fp16_gbs": ROWS * ctx * HKV * D * 4 / (r16 * 1e6),
            "fp16_gqa_gbs": ROWS * ctx * HKV * D * 4 / (r16g * 1e6),
            "int8_gbs": ROWS * ctx * HKV * D * 2 / (r8 * 1e6),
            "int8_vs_fp16": r16 / r8,
            "int8_vs_gqa": r16g / r8,
            "gqa_gain": r16 / r16g,
        }
        rows_out.append(row)
        print(f"ctx {ctx:4d} | fp16 {r16*1e3:7.1f} us ({row['fp16_gbs']:5.1f} GB/s) "
              f"| fp16+gqa {r16g*1e3:7.1f} us ({row['fp16_gqa_gbs']:5.1f} GB/s) "
              f"| int8 {r8*1e3:7.1f} us ({row['int8_gbs']:5.1f} GB/s) "
              f"| int8/fp16 {row['int8_vs_fp16']:.2f}x  int8/gqa {row['int8_vs_gqa']:.2f}x "
              f"| gqa {row['gqa_gain']:.2f}x", flush=True)

    out = Path(__file__).resolve().parent / "data" / "kv_bytes.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(rows_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
