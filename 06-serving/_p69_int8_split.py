"""拆开看 int8 的误差来自哪一半：只量化权重（W8A16）、只量化激活（W16A8）、都量化。

用 fp16 GEMM 做"仿真"：把要量化的那一侧先量化再反量化回 fp16，另一侧保持原样。
这样 GEMM 本身是精确的，测出来的误差纯是量化误差，能直接回答"该往哪边投优化"。
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from engine import PagedEngine  # noqa: E402


class SimLinear(torch.nn.Module):
    """`mode` 可改：w8 / a8 / both / fp16，四档都用同一个模块，方便同进程对比。"""

    # register_buffer 的属性不声明的话，pyright 会推成 `Tensor | Module`，forward 报假错。
    w: torch.Tensor
    wq: torch.Tensor
    sw: torch.Tensor
    inv_s: torch.Tensor | None
    bias: torch.Tensor | None

    def __init__(self, base: torch.nn.Linear, smooth: torch.Tensor | None = None):
        super().__init__()
        w = base.weight.detach().float()
        if smooth is not None:
            s = smooth.to(w.device).float().reshape(1, -1)
            w = w * s
            self.register_buffer("inv_s", (1.0 / s.reshape(-1)).to(torch.float16))
        else:
            self.register_buffer("inv_s", None)
        sw = (w.abs().amax(dim=1) / 127.0).clamp_min(1e-12)
        w8 = (w / sw[:, None]).round().clamp_(-128, 127)
        self.register_buffer("w", w.to(torch.float16))
        self.register_buffer("wq", (w8 * sw[:, None]).to(torch.float16))
        self.register_buffer("sw", sw)
        self.bias = None if base.bias is None else base.bias.detach()
        self.out_features = base.out_features
        self.mode = "fp16"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1]).to(torch.float16)
        if self.inv_s is not None:
            flat = flat * self.inv_s
        if self.mode in ("a8", "both"):
            sx = (flat.abs().amax(dim=-1, keepdim=True).float() / 127.0).clamp_min(1e-12)
            flat = ((flat.float() / sx).round().clamp_(-128, 127) * sx).to(torch.float16)
        w = self.wq if self.mode in ("w8", "both") else self.w
        out = flat @ w.t()
        if self.bias is not None:
            out = out + self.bias
        return out.view(*shape[:-1], self.out_features)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=320)
    ap.add_argument("--calib", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=0.5)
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
        print(f"fp16 两遍 rel {(logits() - a).norm() / a.norm():.8f}")

        xmax: dict[str, torch.Tensor] = {}
        hooks = []

        def make_hook(name: str):
            def hook(mod, inp, _out):
                x = inp[0].detach().float()
                v = x.abs().amax(dim=tuple(range(x.dim() - 1)))
                xmax[name] = v if name not in xmax else torch.maximum(xmax[name], v)
            return hook

        for name, mod in eng.model.model.named_modules():
            if isinstance(mod, torch.nn.Linear):
                hooks.append(mod.register_forward_hook(make_hook(name)))
        for i in range(args.calib):
            eng.prefill(i, prompts[i], 0, blocks[i])
        for h in hooks:
            h.remove()

        smooth: dict[str, torch.Tensor] = {}
        for name, mod in eng.model.model.named_modules():
            if not isinstance(mod, torch.nn.Linear) or name not in xmax:
                continue
            wmax = mod.weight.detach().float().abs().amax(dim=0).clamp_min(1e-5)
            s = xmax[name].clamp_min(1e-5).pow(args.alpha) / wmax.pow(1.0 - args.alpha)
            s = s.clamp(1e-3, 1e3)
            smooth[name] = s / s.mean()

        sims: list[SimLinear] = []

        def replace(module: torch.nn.Module, prefix: str = "") -> None:
            for name, child in list(module.named_children()):
                key = prefix + name
                if isinstance(child, torch.nn.Linear):
                    sim = SimLinear(child, smooth.get(key)).to(child.weight.device)
                    setattr(module, name, sim)
                    sims.append(sim)
                else:
                    replace(child, key + ".")

        replace(eng.model.model)
        eng._qkv_w = [None] * len(eng.model.model.layers)
        print(f"仿真层：{len(sims)} 个")

        for mode in ("fp16", "w8", "a8", "both"):
            for s in sims:
                s.mode = mode
            c = logits()
            rel = float((c - a).norm() / a.norm())
            top1 = float((c.argmax(-1) == a.argmax(-1)).float().mean())
            print(f"{mode:<5} rel {rel:.5f} | top-1 {top1 * 100:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
