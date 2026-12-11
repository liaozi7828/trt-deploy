"""int8 能不能替掉 fp8：`torch._int_mm` 的速度、以及逐 token/逐通道 int8 的精度。

fp8 e4m3 只有 3 位尾数，单 GEMM 误差 3.7%，进模型后被放大成 100%+。int8 是 7 位尾数
（定点、每 127 一档），同样的 per-token / per-channel 配方误差应该小一个数量级。
这脚本只量三件事：raw 版 GEMM 时间、epilogue（int32→fp16 并乘两个 scale）的时间、
以及相对 fp16 的误差。
"""

from __future__ import annotations

import torch

SHAPES = [
    ("qkv", 512, 2688, 896),
    ("o", 512, 896, 896),
    ("gate", 512, 4864, 896),
    ("up", 512, 4864, 896),
    ("down", 512, 896, 4864),
    ("head", 512, 151936, 896),
]


def bench(fn, iters: int = 20, warm: int = 5) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(True)
    e = torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main() -> None:
    torch.manual_seed(0)
    print(f"{'形状':<6} {'fp16 ms/TF/s':>16} {'int8 mm ms/TF/s':>18} "
          f"{'epilogue ms':>12} {'合计 ms':>8} {'加速':>6} {'rel':>7}")
    tot16 = tot8 = 0.0
    for name, m, n, k in SHAPES:
        x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 2
        w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
        ref = (x.float() @ w.float().t())

        # 逐 token 激活量化 / 逐通道 权重量化
        sx = (x.abs().amax(dim=-1, keepdim=True).float() / 127).clamp_min(1e-12)
        x8 = (x.float() / sx).round().clamp(-127, 127).to(torch.int8)
        sw = (w.abs().amax(dim=1).float() / 127).clamp_min(1e-12)
        w8 = (w.float() / sw[:, None]).round().clamp(-127, 127).to(torch.int8)
        w8_t = w8.t()                                  # (K,N) 列主序

        out32 = torch._int_mm(x8, w8_t)
        epi = lambda: (out32.to(torch.float32) * sx * sw.view(1, -1)).to(torch.float16)  # noqa: E731
        got = epi()

        rel = float((got.float() - ref).norm() / ref.norm())
        t16 = bench(lambda: x @ w.t())
        t8 = bench(lambda: torch._int_mm(x8, w8_t))
        te = bench(epi)
        flops = 2 * m * n * k
        tot16 += t16
        tot8 += t8 + te
        print(f"{name:<6} {t16:7.4f}/{flops / t16 * 1e-9:5.1f} "
              f"{t8:8.4f}/{flops / t8 * 1e-9:5.1f} {te:12.4f} {t8 + te:8.4f} "
              f"{t16 / (t8 + te):6.2f} {rel:7.5f}")
    print(f"\n合计（6 个形状算一遍）：fp16 {tot16:.3f} ms，int8+epilogue {tot8:.3f} ms，"
          f"{tot16 / tot8:.2f}×")


if __name__ == "__main__":
    main()
