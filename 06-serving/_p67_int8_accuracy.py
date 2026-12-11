"""int8（W8A8）的可信精度口径：确定性算法 + 真实 prefill 写池。

沿用 `_p64_fp8_accuracy.py` 的口径（fp16 两遍必须逐位一致），把 fp8 换成 int8。
验收看三件事：logits 相对误差、top-1 一致率、top-5 一致率。
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from engine import PagedEngine  # noqa: E402
from int8_linear import Int8Linear, quantize_linear  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=320)
    ap.add_argument("--scope", choices=("all", "head", "layers"), default="all")
    args = ap.parse_args()

    torch.use_deterministic_algorithms(True)
    bs = 16
    per_row = -(-(args.ctx + 8) // 16)
    rows = args.rows
    eng = PagedEngine(args.model, num_blocks=per_row * rows + 128, block_size=bs,
                      max_rows=rows)
    g = torch.Generator().manual_seed(7)
    prompts = [torch.randint(100, 20000, (args.ctx,), generator=g).tolist()
               for _ in range(rows)]
    blocks = [[i * per_row + j for j in range(per_row)] for i in range(rows)]

    with torch.no_grad():
        for i in range(rows):
            eng.prefill(i, prompts[i], 0, blocks[i])
        nxt = [p[-1] for p in prompts]
        pos = [args.ctx] * rows

        def logits() -> torch.Tensor:
            eng.decode(list(range(rows)), nxt, pos, blocks)
            return eng.model(input_ids=eng.ids[:rows], position_ids=eng.pos[:rows],
                             use_cache=False, return_dict=True).logits[:, -1, :].float()

        a = logits()
        b = logits()
        print(f"fp16 两遍 rel {(b - a).norm() / a.norm():.8f}")

        if args.scope in ("all", "layers"):
            n = quantize_linear(eng.model.model, recursive=True)
            eng._qkv_w = [None] * len(eng.model.model.layers)
            print(f"层内换 int8：{n} 个")
        if args.scope in ("all", "head"):
            eng.model.lm_head = Int8Linear(eng.model.lm_head)
            print("LM head 换 int8")

        c = logits()
        rel = float((c - a).norm() / a.norm())
        top1 = float((c.argmax(-1) == a.argmax(-1)).float().mean())
        i8 = torch.topk(c, 5, -1).indices
        i16 = torch.topk(a, 5, -1).indices
        top5 = float((i8.unsqueeze(-1) == i16.unsqueeze(1)).any(-1).float().mean())
        print(f"int8（{args.scope}）rel {rel:.5f} | top-1 {top1 * 100:.1f}% | "
              f"top-5 {top5 * 100:.1f}%")
        print(f"  最大单点差 {(c - a).abs().max().item():.4f}，"
              f"|logits| 中位 {a.abs().median():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
