"""把 int8 一步拆开：行量化 kernel / GEMM kernel / 两者合计，对 fp16 cuBLAS。
注意：下面的 qkv 用的是 2688=3×896 的"均匀"形状，但本模型是 GQA（q=896、k=128、v=128）；真实形状的测量见 _p98_int8_real_shapes.py。
"""

from __future__ import annotations

import sys

import torch

from int8_linear import _launch, quant_rows, q_row

M = int(sys.argv[1]) if len(sys.argv) > 1 else 512
SHAPES = [
    ("qkv", M, 2688, 896),
    ("o", M, 896, 896),
    ("gate", M, 4864, 896),
    ("down", M, 896, 4864),
    ("head", M, 151936, 896),
]


def bench(fn, iters: int = 30, warm: int = 5) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main() -> None:
    torch.manual_seed(0)
    print(f"{'形状':<6} {'fp16':>8} {'行量化':>8} {'GEMM':>8} {'合计':>8} {'加速':>6} {'rel':>8}")
    t16 = t8 = 0.0
    for name, m, n, k in SHAPES:
        x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 2
        w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
        ref = x.float() @ w.float().t()
        w8, sw = q_row(w)
        x8, sx = quant_rows(x)
        got = _launch(x8, w8, sx, sw)
        rel = float((got.float() - ref).norm() / ref.norm())

        def full() -> torch.Tensor:
            a8, sa = quant_rows(x)
            return _launch(a8, w8, sa, sw)

        t16_ = bench(lambda: x @ w.t())
        tq = bench(lambda: quant_rows(x))
        tk = bench(lambda: _launch(x8, w8, sx, sw))
        tf = bench(full)
        t16 += t16_
        t8 += tf
        print(f"{name:<6} {t16_:8.4f} {tq:8.4f} {tk:8.4f} {tf:8.4f} {t16_ / tf:6.2f} {rel:8.5f}")
    print(f"合计 {t16:.3f} → {t8:.3f} ms，{t16 / t8:.2f}×")


if __name__ == "__main__":
    main()
