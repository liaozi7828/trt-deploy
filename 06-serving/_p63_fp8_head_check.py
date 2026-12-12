"""先证明"同一状态跑两遍 fp16 结果一致"，再看只换 LM head 差多少。

如果 A/B 两遍 fp16 就差很多，那前面所有"logits rel"的读数都是测量假象。
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from engine import PagedEngine
from fp8_linear import Fp8Linear


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / b.norm())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--ctx", type=int, default=320)
    args = ap.parse_args()

    bs, per_row = 16, -(-args.ctx // 16)
    eng = PagedEngine(args.model, num_blocks=per_row * args.rows, block_size=bs,
                      max_rows=args.rows)
    rows = args.rows
    head_in: dict[str, torch.Tensor] = {}

    def hook(_m, inp, _o):
        head_in["x"] = inp[0].detach().float().clone()

    eng.model.lm_head.register_forward_hook(hook)

    with torch.no_grad():
        eng.ids[:rows] = torch.randint(0, 1000, (rows, 1), device="cuda")
        eng.pos[:rows] = args.ctx - 1
        eng.seq[:rows] = args.ctx
        eng.block_table[:rows].fill_(0)
        for i in range(rows):
            eng.block_table[i, :per_row] = torch.arange(i * per_row, (i + 1) * per_row,
                                                        dtype=torch.int32, device="cuda")
        eng._active_rows = rows

        def logits() -> torch.Tensor:
            return eng.model(input_ids=eng.ids[:rows], position_ids=eng.pos[:rows],
                             use_cache=False, return_dict=True).logits[:, -1, :].float()

        a = logits()
        b = logits()
        print(f"fp16 跑两遍：rel {rel(b, a):.6f}")

        # 只换 head
        w = eng.model.lm_head.weight.detach()
        eng.model.lm_head = Fp8Linear(eng.model.lm_head)
        c = logits()
        print(f"只换 LM head：rel {rel(c, a):.6f}  "
              f"top-1 一致 {float((c.argmax(-1) == a.argmax(-1)).float().mean()) * 100:.1f}%")

        # 离线复核：同一份 head 输入，fp16 线性 vs Fp8Linear
        x = head_in["x"].reshape(-1, w.shape[1])
        fp8 = Fp8Linear(torch.nn.Linear(w.shape[1], w.shape[0], bias=False,
                                        device=w.device, dtype=w.dtype))
        fp8.w8_t.copy_(Fp8Linear(torch.nn.Linear(w.shape[1], w.shape[0], bias=False,
                                                device=w.device, dtype=w.dtype)).w8_t)
        out16 = F.linear(x, w)
        out8 = torch._scaled_mm(
            (x / ((x.abs().mean(dim=-1, keepdim=True) * 3 / 448).clamp_min(1e-12))
             ).clamp(-448, 448).to(torch.float8_e4m3fn),
            (w.float() / (w.float().abs().amax(dim=1).clamp_min(1e-12) / 448)[:, None]
             ).to(torch.float8_e4m3fn).t(),
            ((x.abs().mean(dim=-1, keepdim=True) * 3 / 448).clamp_min(1e-12)).max(),
            (w.float().abs().amax(dim=1).clamp_min(1e-12) / 448).max(),
            out_dtype=torch.float16).float()
        sw = (w.float().abs().amax(dim=1).clamp_min(1e-12) / 448)
        out8 = out8 * ((x.abs().mean(dim=-1, keepdim=True) * 3 / 448).clamp_min(1e-12)
                       / ((x.abs().mean(dim=-1, keepdim=True) * 3 / 448).clamp_min(1e-12)).max()
                       ) * (sw / sw.max())
        print(f"离线逐值复核 head：fp8 vs fp16 rel {rel(out8, out16):.6f}")
        print(f"  head 输入通道离群比 {float(x.abs().amax(0).max() / x.abs().amax(0).median()):.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
