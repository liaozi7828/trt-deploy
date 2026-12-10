"""形状决定的上限：同样一块 5060，M=256 的 GEMM 能跑多少 TFLOP/s？

为什么需要这个：`_p23_scale.py` 里 decode 一步在 256 行时是 21.6 ms，按结构账
每步 268 GFLOP → 12.4 TFLOP/s，而本机"峰值" 33.7 TFLOP/s 是 2048³ 大矩阵乘量出来
的。M=256 的矩阵乘网格只有 ceil(256/128)×ceil(N/128) 个 CTA，26 个 SM 都填不满，
**它的上限本来就不是 33.7**。不先把"这个形状自己能做到多少"量出来，就分不清
"还差多少是优化空间"和"这形状就到这"。

测三组形状（都按 Qwen2.5-0.5B 的真实尺寸）：

  MLP   (M, 4864, 896)   每层一次
  Attn  (M, 896, 896)    每层一次（qkv+o 合成一个方块乘）
  Head  (M, 151936, 896) LM head，只有 decode 每次都要跑

用法：
    python3 _p25_shape.py            # 默认 M = 64..2048
    python3 _p25_shape.py --ms 128,256,512,1024
"""
from __future__ import annotations

import argparse
import time


def bench(m: int, n: int, k: int, reps: int = 30, warm: int = 5,
          dtype=None) -> float:
    import torch
    a = torch.randn(m, k, dtype=dtype, device="cuda")
    b = torch.randn(k, n, dtype=dtype, device="cuda")
    for _ in range(warm):
        a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / reps
    del a, b
    return 2.0 * m * n * k / dt / 1e12


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="64,128,192,256,320,384,512,768,1024,2048")
    ap.add_argument("--reps", type=int, default=30)
    args = ap.parse_args()
    ms = [int(x) for x in args.ms.split(",") if x]

    import torch
    print(f"GPU: {torch.cuda.get_device_name(0)}  SM {torch.cuda.get_device_properties(0).multi_processor_count}")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    for m in ms:
        mlp = bench(m, 4864, 896, args.reps, dtype=torch.float16)
        attn = bench(m, 896, 896, args.reps, dtype=torch.float16)
        head = bench(m, 151936, 896, max(3, args.reps // 6), dtype=torch.float16)

        def t(m_, n_, k_, rate):
            return 2 * m_ * n_ * k_ / 1e12 / rate if rate > 0 else float("inf")

        # 24 层、每层 3 个 MLP 形状 + 4 个 896² 形状，再加一次 LM head
        step_t = 24 * (3 * t(m, 4864, 896, mlp) + 4 * t(m, 896, 896, attn)) \
            + t(m, 151936, 896, head)
        step_f = (24 * (3 * 2 * m * 4864 * 896 + 4 * 2 * m * 896 * 896)
                  + 2 * m * 151936 * 896) / 1e12
        print(f"M {m:>5}: MLP {mlp:>5.1f}  Attn {attn:>5.1f}  Head {head:>5.1f} TFLOP/s"
              f"  → 按这些形状折算一步 {step_t * 1e3:>6.2f} ms / {step_f:>6.2f} TFLOP"
              f" = {step_f / step_t if step_t else 0:>5.1f} TFLOP/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
