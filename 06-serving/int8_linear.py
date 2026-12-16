"""W8A8：权重逐输出通道 int8、激活逐 token int8，一行一个量化 kernel + 一个 int8 GEMM。

三条实测教训（都在 `_p65`–`_p74` 里）：
  1. `torch._int_mm` 出的 int32 要在外面反量化，head 上光 epilogue 就 9.1 ms —— 必须融进
     kernel 的 epilogue；
  2. 激活在 kernel 外先量化成 int8 也不行：`(x.abs().float().amax + div + round + clamp +
     to(int8))` 是六七个独立 kernel，512×896 一次要 0.11–0.39 ms，乘以每层 5 个 GEMM×24 层
     就是 13 ms —— 比省下的算力还多。现在改成 `_quant_rows` 一个 kernel 出 int8 + 每行
     scale（SmoothQuant 的 `1/s` 也直接在里面乘，不再单独铺一个逐元素 mul kernel）；
  3. int8 有 7 位尾数，单 GEMM rel 1.1%（fp8 e4m3 只有 3 位、3.7%，进模型直接崩）。
     精度上真正的杠杆是"哪些层不进 int8"：down_proj 单独量化就到 top-1 85.9%，留在
     fp16 后 92%，再叠 SmoothQuant（alpha=0.5）更稳。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _w8a8_mm(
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

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    safe_m = offs_m % M
    safe_n = offs_n % N

    rm = tl.load(SX + safe_m)                       # (BLOCK_M,) 每 token 的 absmax/127
    a_ptrs = A + (safe_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_k[:, None] * stride_bk + safe_n[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=m_mask[:, None], other=0)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b, out_dtype=tl.int32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    rn = tl.load(SW + safe_n)
    out = acc.to(tl.float32) * rm[:, None] * rn[None, :]
    c_ptrs = C + (offs_m[:, None] * stride_cm + safe_n[None, :] * stride_cn)
    tl.store(c_ptrs, out.to(tl.float16), mask=m_mask[:, None])


@triton.jit
def _quant_rows(X, Q, S, INV, M, K, stride_x,
                BLOCK_K: tl.constexpr, HAS_INV: tl.constexpr):
    """一行一个 program：扫两遍，先求 absmax（顺手乘 SmoothQuant 的 1/s），再写 int8 + 每行 scale。

    `x * inv` 之后必须回落到 fp16 再转 fp32：旧的实现是在外面做 `flat * inv_s`（fp16×fp16
    出 fp16），这里留在 f32 会让舍入差一档 —— 实测 64 行 top-1 从 96.9% 掉到 93.8%，
    回落后逐位一致。多这一条 cast 不花钱（仍在同一个 kernel 里）。
    """
    row = tl.program_id(0)
    if row < M:
        offs = tl.arange(0, BLOCK_K)
        base = X + row * stride_x
        amax = 0.0
        for k0 in range(0, K, BLOCK_K):
            idx = k0 + offs
            m = idx < K
            x = tl.load(base + idx, mask=m, other=0.0).to(tl.float32)
            if HAS_INV:
                x = (x * tl.load(INV + idx, mask=m, other=0.0).to(tl.float32)).to(tl.float16).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(x)))
        s = tl.maximum(amax / 127.0, 1e-12)
        for k0 in range(0, K, BLOCK_K):
            idx = k0 + offs
            m = idx < K
            x = tl.load(base + idx, mask=m, other=0.0).to(tl.float32)
            if HAS_INV:
                x = (x * tl.load(INV + idx, mask=m, other=0.0).to(tl.float32)).to(tl.float16).to(tl.float32)
            x = x / s
            x = x + tl.where(x >= 0, 0.5, -0.5)
            xi = tl.minimum(tl.maximum(x.to(tl.int32), -128), 127)
            tl.store(Q + row * stride_x + idx, xi.to(tl.int8), mask=m)
        tl.store(S + row, s)


def quant_rows(x: torch.Tensor,
               inv_s: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = x.shape
    q = torch.empty((M, K), device=x.device, dtype=torch.int8)
    s = torch.empty((M,), device=x.device, dtype=torch.float32)
    _quant_rows[(M,)](  # pyright: ignore[reportCallIssue]
        x, q, s, x if inv_s is None else inv_s,
        M, K, x.stride(0), BLOCK_K=1024, HAS_INV=inv_s is not None,  # pyright: ignore[reportArgumentType]
    )
    return q, s


def _launch(x8: torch.Tensor, w8: torch.Tensor, sx: torch.Tensor, sw: torch.Tensor,
            block_n: int = 128) -> torch.Tensor:
    M, K = x8.shape
    N = w8.shape[0]
    bm = 64 if M >= 64 else 16
    c = torch.empty((M, N), device=x8.device, dtype=torch.float16)
    grid = (triton.cdiv(M, bm) * (N // block_n),)
    _w8a8_mm[grid](
        x8, w8.t(), c, sx, sw,
        M, N, K,
        x8.stride(0), x8.stride(1),
        w8.t().stride(0), w8.t().stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=bm, BLOCK_N=block_n, BLOCK_K=64, GROUP_M=8,
        num_warps=4, num_stages=3,  # pyright: ignore[reportCallIssue]  # triton 启动参数 pyright 不认
    )
    return c


def w8a8_mm(x: torch.Tensor, w8: torch.Tensor, sw: torch.Tensor,
            block_n: int = 128, inv_s: torch.Tensor | None = None) -> torch.Tensor:
    """x: (M, K) fp16 → (M, N) fp16。两个 kernel：行量化 + int8 GEMM。"""
    x8, sx = quant_rows(x, inv_s)
    return _launch(x8, w8, sx, sw, block_n)


def q_row(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(M, K) → int8 + 每行一个 fp32 scale（权重离线量化用）。"""
    s = (t.abs().float().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12)
    q = (t.float() / s).round().clamp_(-128, 127).to(torch.int8)
    return q, s.reshape(-1)


class Int8Linear(nn.Module):
    """替换 nn.Linear：权重 int8 + 每输出通道一个 fp32 scale；可选 SmoothQuant 平滑。"""

    # 显式声明 register_buffer 的类型，否则 pyright 会把它们推成 `Tensor | Module`
    # （nn.Module.__getattr__ 的返回类型），forward 里的 `flat * self.inv_s` 报假错。
    w8: torch.Tensor
    sw: torch.Tensor
    inv_s: torch.Tensor | None
    bias: torch.Tensor | None

    def __init__(self, base: nn.Linear, smooth: torch.Tensor | None = None):
        super().__init__()
        w = base.weight.detach().float()
        if smooth is not None:
            s = smooth.to(w.device).float().reshape(1, -1)
            w = w * s
            self.register_buffer("inv_s", (1.0 / s.reshape(-1)).to(base.weight.dtype))
        else:
            self.register_buffer("inv_s", None)
        wq, sw = q_row(w)
        self.register_buffer("w8", wq)
        self.register_buffer("sw", sw)
        self.bias = None if base.bias is None else base.bias.detach()
        self.in_features = base.in_features
        self.out_features = base.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        if flat.dtype != torch.float16:
            flat = flat.to(torch.float16)
        out = w8a8_mm(flat, self.w8, self.sw, inv_s=self.inv_s)
        if self.bias is not None:
            out = out + self.bias
        return out.view(*shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, int8×int8"


def quantize_linear(module: nn.Module, recursive: bool = True,
                    skip: tuple[str, ...] = (),
                    smooth: dict[str, torch.Tensor] | None = None,
                    prefix: str = "") -> int:
    n = 0
    for name, child in list(module.named_children()):
        if name in skip:
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name,
                    Int8Linear(child, None if smooth is None else smooth.get(prefix + name)))
            n += 1
        elif recursive:
            n += quantize_linear(child, recursive=True, skip=skip, smooth=smooth,
                                 prefix=f"{prefix}{name}.")
    return n


def collect_input_max(module: nn.Module, store: dict[str, torch.Tensor],
                      prefix: str = "") -> list:
    """挂 forward hook 收每个 Linear 输入的逐通道 absmax（SmoothQuant 标定用）。"""
    hooks = []

    def make(name: str):
        def hook(_mod, inp, _out):
            x = inp[0].detach().float()
            v = x.abs().amax(dim=tuple(range(x.dim() - 1)))
            store[name] = v if name not in store else torch.maximum(store[name], v)
        return hook

    for name, child in module.named_children():
        key = prefix + name
        if isinstance(child, nn.Linear):
            hooks.append(child.register_forward_hook(make(key)))
        else:
            hooks.extend(collect_input_max(child, store, key + "."))
    return hooks


def smooth_scales(module: nn.Module, xmax: dict[str, torch.Tensor],
                  alpha: float = 0.5, prefix: str = "") -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for name, child in module.named_children():
        key = prefix + name
        if isinstance(child, nn.Linear) and key in xmax:
            wmax = child.weight.detach().float().abs().amax(dim=0).clamp_min(1e-5)
            s = xmax[key].clamp_min(1e-5).pow(alpha) / wmax.pow(1.0 - alpha)
            s = s.clamp(1e-3, 1e3)
            out[key] = s / s.mean()
        else:
            out.update(smooth_scales(child, xmax, alpha, key + "."))
    return out


def count_int8(module: nn.Module) -> int:
    return sum(1 for m in module.modules() if isinstance(m, Int8Linear))
