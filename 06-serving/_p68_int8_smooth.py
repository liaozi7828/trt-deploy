"""SmoothQuant：把激活的离群通道折进权重，再看 W8A8 的精度回来多少。

朴素 W8A8（逐 token 激活 / 逐通道权重）在 `_p67` 上是 rel 0.132、top-1 68.8%。
病根是激活里有少数通道的 absmax 是中位数的几十倍（`_p58` 实测 5–83 倍），逐 token
一个 scale 时被离群通道撑满，正常通道只剩几个格子。

做法：用真实 prefill 的激活统计算逐通道平滑系数
    s_j = xmax_j^alpha / wmax_j^(1-alpha)
把权重乘 s、激活除 s，两边动态范围都变均匀，再各自量化。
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
    ap.add_argument("--calib", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=0.5)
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

        # ---- 1) 标定：跑真实 prefill，收每个 Linear 输入的逐通道 absmax ----
        xmax: dict[str, torch.Tensor] = {}
        hooks = []

        def make_hook(name: str):
            def hook(mod, inp, _out):
                x = inp[0].detach().float()
                v = x.abs().amax(dim=tuple(range(x.dim() - 1)))
                if name in xmax:
                    xmax[name] = torch.maximum(xmax[name], v)
                else:
                    xmax[name] = v
            return hook

        for name, mod in eng.model.model.named_modules():
            if isinstance(mod, torch.nn.Linear):
                hooks.append(mod.register_forward_hook(make_hook(name)))
        with torch.no_grad():
            for i in range(args.calib):
                eng.prefill(i, prompts[i], 0, blocks[i])
        for h in hooks:
            h.remove()

        # ---- 2) 算平滑系数 s_j ----
        calib_blocks = [[i * per_row + j for j in range(per_row)] for i in range(args.rows)]
        del calib_blocks
        smooth: dict[str, torch.Tensor] = {}
        ratios = []
        for name, mod in eng.model.model.named_modules():
            if not isinstance(mod, torch.nn.Linear) or name not in xmax:
                continue
            wmax = mod.weight.detach().float().abs().amax(dim=0)      # 逐输入通道
            xm = xmax[name].clamp_min(1e-5)
            s = xm.pow(args.alpha) / wmax.clamp_min(1e-5).pow(1.0 - args.alpha)
            s = s.clamp(1e-3, 1e3)
            s = s / s.mean()                                          # 别把数值搬出 fp16 范围
            smooth[name] = s
            ratios.append(float((xm / xm.median()).max()))
        if ratios:
            print(f"标定完成：{len(smooth)} 个 Linear，激活通道离群最大 {max(ratios):.1f}×")
            print(f"alpha={args.alpha}，s 范围 {min(float(v.min()) for v in smooth.values()):.3f}"
                  f"–{max(float(v.max()) for v in smooth.values()):.3f}")

        # ---- 3) 换 int8 + 平滑 ----
        n = quantize_linear(eng.model.model, recursive=True, smooth=smooth)
        eng._qkv_w = [None] * len(eng.model.model.layers)
        print(f"层内换 int8（带平滑）：{n} 个")
        if args.scope in ("all", "head"):
            eng.model.lm_head = Int8Linear(eng.model.lm_head)
            print("LM head 换 int8（不平滑，head 输入是最后一层 norm 输出）")

        c = logits()
        rel = float((c - a).norm() / a.norm())
        top1 = float((c.argmax(-1) == a.argmax(-1)).float().mean())
        i8 = torch.topk(c, 5, -1).indices
        i16 = torch.topk(a, 5, -1).indices
        top5 = float((i8.unsqueeze(-1) == i16.unsqueeze(1)).any(-1).float().mean())
        print(f"int8+smooth（alpha={args.alpha}）rel {rel:.5f} | top-1 {top1 * 100:.1f}% "
              f"| top-5 {top5 * 100:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
