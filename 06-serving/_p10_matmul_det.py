"""非确定性定位第二版：测 `F.linear`（带 bias 的 addmm），不是裸 matmul。

第一版测 `torch.matmul` 的四个形状全部 0/60 次不同 → 非确定性不在裸 GEMM 上。
模型里实际走的是 `nn.Linear` → `F.linear(x, w, b)` → `addmm`，kernel 选择不同。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def count(tag: str, m: int, k: int, n: int, repeats: int = 60) -> None:
    torch.manual_seed(0)
    a = torch.randn(m, k, dtype=torch.float16, device="cuda")
    w = torch.randn(n, k, dtype=torch.float16, device="cuda")
    b = torch.randn(n, dtype=torch.float16, device="cuda")
    ref = F.linear(a, w, b).clone()
    variants = 0
    worst = 0.0
    with torch.no_grad():
        for _ in range(repeats):
            out = F.linear(a, w, b)
            d = (out.float() - ref.float()).abs().max().item()
            if d > 0:
                variants += 1
                worst = max(worst, d)
    flag = "" if variants == 0 else "   <== 不确定"
    print(f"  {tag:26s}: {variants}/{repeats} 次不同，worst={worst:.3e}{flag}")


SHAPES = [
    ("q/k/v/o 896->896", 16, 896, 896),
    ("gate/up 896->4864", 16, 896, 4864),
    ("down 4864->896", 16, 4864, 896),
    ("lm_head 896->151936", 16, 896, 151936),
]


def main() -> int:
    print("== F.linear, allow_fp16_reduced_precision_reduction = True（默认）")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
    for tag, m, k, n in SHAPES:
        count(tag, m, k, n)

    print("== F.linear, allow_fp16_reduced_precision_reduction = False")
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    for tag, m, k, n in SHAPES:
        count(tag, m, k, n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
