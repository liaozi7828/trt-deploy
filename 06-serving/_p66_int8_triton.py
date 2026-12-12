"""int8 GEMM 的融合反量化：先确认 Triton 的 int8 `tl.dot` 在这张卡（sm_120）上能跑，
再把 scale 乘进 epilogue —— 不然 `_int_mm` 之后那条 `int32 → fp32 → 乘 scale → fp16`
的独立 kernel 比 GEMM 本身还贵（`_p65` 实测 head 的 epilogue 9.1 ms）。

对照三条路径：fp16 cuBLAS、`torch._int_mm` + 独立 epilogue、本文件的融合 kernel。
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

SHAPES = [
    ("qkv", 512, 2688, 896),
    ("o", 512, 896, 896),
    ("gate", 512, 4864, 896),
    ("up", 512, 4864, 896),
    ("down", 512, 896, 4864),
    ("head", 512, 151936, 896),
]


@triton.jit
def _int8_mm(
    A, B, C, SX, SW,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = A + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b, out_dtype=tl.int32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    rm = tl.load(SX + (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M)
    rn = tl.load(SW + (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N)
    out = acc.to(tl.float32) * rm[:, None] * rn[None, :]
    c_ptrs = C + (offs_am[:, None] * stride_cm + offs_bn[None, :] * stride_cn)
    tl.store(c_ptrs, out.to(tl.float16))


def fused_int8_mm(x8: torch.Tensor, w8: torch.Tensor, sx: torch.Tensor, sw: torch.Tensor,
                  block_m: int = 64, block_n: int = 128, block_k: int = 64) -> torch.Tensor:
    M, K = x8.shape
    N = w8.shape[0]
    c = torch.empty((M, N), device=x8.device, dtype=torch.float16)
    grid = (triton.cdiv(M, block_m) * triton.cdiv(N, block_n),)
    _int8_mm[grid](
        x8, w8.t(), c, sx.reshape(-1), sw.reshape(-1),
        M, N, K,
        x8.stride(0), x8.stride(1),
        w8.t().stride(0), w8.t().stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, GROUP_M=8,
        num_warps=4, num_stages=3,  # pyright: ignore[reportCallIssue]  # triton 启动参数
    )
    return c


def quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s = (x.abs().amax(dim=-1, keepdim=True).float() / 127).clamp_min(1e-12)
    return (x.float() / s).round().clamp(-127, 127).to(torch.int8), s


def bench(fn, iters: int = 20, warm: int = 5) -> float:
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
    print(f"{'形状':<6} {'fp16':>7} {'int8raw':>8} {'int8+epi':>8} {'融合kernel':>10} "
          f"{'TF/s':>6} {'对fp16':>7} {'rel':>8}")
    tot16 = tot_f = 0.0
    for name, m, n, k in SHAPES:
        x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 2
        w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
        ref = x.float() @ w.float().t()
        x8, sx = quant(x)
        sww = (w.abs().amax(dim=1).float() / 127).clamp_min(1e-12)
        w8 = (w.float() / sww[:, None]).round().clamp(-127, 127).to(torch.int8)
        w8_t = w8.t()

        got = fused_int8_mm(x8, w8, sx, sww)
        rel = float((got.float() - ref).norm() / ref.norm())

        out32 = torch._int_mm(x8, w8_t)
        epi = lambda: (out32.to(torch.float32) * sx * sww.view(1, -1)).to(torch.float16)  # noqa: E731

        t16 = bench(lambda: x @ w.t())
        t8 = bench(lambda: torch._int_mm(x8, w8_t))
        te = bench(epi)
        tf = bench(lambda: fused_int8_mm(x8, w8, sx, sww))
        flops = 2 * m * n * k
        tot16 += t16
        tot_f += tf
        print(f"{name:<6} {t16:7.4f} {t8:8.4f} {t8 + te:8.4f} {tf:10.4f} "
              f"{flops / tf * 1e-9:6.1f} {t16 / tf:7.2f} {rel:8.5f}")
    print(f"\n合计：fp16 {tot16:.3f} ms，融合 int8 {tot_f:.3f} ms，{tot16 / tot_f:.2f}×")


if __name__ == "__main__":
    main()
