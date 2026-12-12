"""把 `nn.Linear` 换成 fp8（e4m3）权重 + fp8 激活的版本。

为什么要它：本机 fp16 cuBLAS 大矩阵乘稳态 26.6 TFLOP/s，一步里的 GEMM 已经跑到
26.3（99%）；而 `torch._scaled_mm` 在 sm_120 上实测 48.1 TFLOP/s（6 个真实形状加权
1.97×，见 `_p53_fp8_gemm.py`）。所以"GEMM 封顶"封的是 fp16，不是这张卡。

**scale 语义（踩过的坑，`_p56_fp8_semantics.py`）**：这个 build 的 `_scaled_mm` 在
RowWise 模式（scale_a `(M,1)`、scale_b `(1,N)`）下给不出 `(a8@b8)*sa*sb`，实测与
逐元素预期差 ~50%，换成逐张量（两个 scalar float32）后就对上了。所以这里用
**逐张量**：激活一个 scale、权重一个 scale。精度代价见 `_p55`（单 GEMM 相对误差
约 3.7%），要更准就得把每通道 scale 挪到输出侧再乘一次（多一个 elementwise kernel）。
"""

from __future__ import annotations

import torch
import torch.nn as nn

E4M3 = torch.float8_e4m3fn
FP8_MAX = 448.0          # e4m3 的最大可表示值


class Fp8Linear(nn.Module):
    """权重常驻 fp8；激活每次前向现量化（逐张量 scale）。

    输入可以是 2-D 或 3-D（`(b, n, hidden)`），内部摊平成 2-D 算完再摊回去。
    """

    # 显式声明 register_buffer 的属性类型：否则 pyright 会把 `self.w8_t` 推成
    # `Tensor | Module`（nn.Module.__getattr__ 的返回类型），forward 里报假错。
    w8_t: torch.Tensor
    w_corr: torch.Tensor
    w_max: torch.Tensor
    bias: torch.Tensor | None

    def __init__(self, lin: nn.Linear) -> None:
        super().__init__()
        w = lin.weight.detach()
        if w.dim() != 2:
            raise ValueError(f"Fp8Linear 只支持 2-D 权重，收到 {tuple(w.shape)}")
        self.in_features = int(w.shape[1])
        self.out_features = int(w.shape[0])
        self.bias = None if lin.bias is None else lin.bias.detach().clone()

        w32 = w.to(torch.float32)
        w_scale = (w32.abs().amax(dim=1).clamp_min(1e-12)
                   / FP8_MAX).to(torch.float32)              # (N,) 每输出通道
        w8 = (w32 / w_scale[:, None]).to(E4M3)               # (N,K) 连续
        w_max = w_scale.max().to(torch.float32)              # 标量：只用于把中间值压回 fp16 范围
        self.register_buffer("w8_t", w8.t(), persistent=False)      # (K,N) 列主序
        self.register_buffer("w_corr", (w_scale / w_max).view(1, -1), persistent=False)
        self.register_buffer("w_max", w_max.view(1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.in_features) if x.dim() != 2 else x
        x32 = x2.to(torch.float32)
        # 激活按 token 行、权重按输出通道各一个 scale。`_scaled_mm` 的 RowWise 模式
        #   在这个 build 上不对（`_p56`），所以外面只传两个标量保证不溢出 fp16，
        #   真正的逐行/逐通道 scale 在输出侧补乘（inductor 会把它们融进一个 kernel）。
        #
        #   **用 mean 而不是 max**：Qwen 的隐藏态有离群通道（个别通道 |x| 比典型值大
        #   两个数量级），按 max 定 scale 会让其余通道只剩几格 e4m3 —— 实测这样全模型
        #   logits 差 107%、top-1 只有 4.7%（等于退化成随机）。改成 3×mean（高斯下约
        #   等于 p99）后，离群值被 clamp 饱和、主体保住精度。
        x_scale = ((x32.abs().mean(dim=-1, keepdim=True) * 3.0
                    / FP8_MAX).clamp_min(1e-12)).to(torch.float32)          # (M,1)
        x_max = x_scale.max().clamp_min(1e-12)               # 标量
        x8 = (x32 / x_scale).clamp(-FP8_MAX, FP8_MAX).to(E4M3)
        out = torch._scaled_mm(x8, self.w8_t, x_max, self.w_max,
                               out_dtype=torch.float16)
        out = out * (x_scale / x_max) * self.w_corr
        if self.bias is not None:
            out = out + self.bias
        out = out.to(torch.float16)          # 上面的 scale 是 fp32，乘完会被提升
        if x.dim() != 2:
            out = out.reshape(*lead, self.out_features)
        return out

    def extra_repr(self) -> str:
        return (f"in={self.in_features}, out={self.out_features}, "
                f"bias={self.bias is not None}, dtype=fp8_e4m3")


def quantize_linear(module: nn.Module, recursive: bool, skip: tuple[str, ...] = ()) -> int:
    """把 `module` 下（`recursive=False` 时只看直接子模块）的 `nn.Linear` 换掉。"""
    done = 0
    for name, child in list(module.named_children()):
        if name in skip:
            continue
        if isinstance(child, nn.Linear):
            setattr(module, name, Fp8Linear(child))
            done += 1
        elif recursive:
            done += quantize_linear(child, True)
    return done


def count_fp8(module: nn.Module) -> int:
    return sum(1 for m in module.modules() if isinstance(m, Fp8Linear))
