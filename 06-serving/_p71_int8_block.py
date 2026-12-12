"""int8 分块量化（每 128 个输入通道一组 scale）：能不能把精度拉回来。

`_p70` 的结论是 down_proj 最敏感（单独量化就到 0.097 / 85.9%），因为 SwiGLU 输出有
离群通道。业界做法是把 scale 从"每 token 一个"换成"每 token 每 128 通道一个"
（DeepSeek-V3 的 W8A8 blockwise），离群值只污染自己那一组。

这里先用 fp16 仿真把精度测出来（GEMM 本身精确，只有量化误差），再决定要不要把
kernel 改成按组反量化。
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from engine import PagedEngine  # noqa: E402


def q_block(t: torch.Tensor, block: int = 128) -> torch.Tensor:
    k = t.shape[-1]
    g = k // block
    v = t.float().reshape(*t.shape[:-1], g, block)
    s = (v.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12)
    return ((v / s).round().clamp_(-128, 127) * s).reshape(t.shape).to(torch.float16)


def q_row(t: torch.Tensor) -> torch.Tensor:
    s = (t.float().abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12)
    return ((t.float() / s).round().clamp_(-128, 127) * s).to(torch.float16)


class SimLinear(torch.nn.Module):
    """w_mode / x_mode: 'none' | 'row' | 'block'。"""

    # register_buffer 的属性不声明的话，pyright 会推成 `Tensor | Module`，forward 报假错。
    w0: torch.Tensor
    w: torch.Tensor
    inv_s: torch.Tensor | None
    bias: torch.Tensor | None

    def __init__(self, base: torch.nn.Linear, block: int = 128):
        super().__init__()
        self.register_buffer("w0", base.weight.detach().float().clone())
        self.bias = None if base.bias is None else base.bias.detach()
        self.out_features = base.out_features
        self.register_buffer("w", self.w0.to(torch.float16))
        self.register_buffer("inv_s", None)
        self.block = block
        self.w_mode = "none"
        self.x_mode = "none"

    def set_smooth(self, s: torch.Tensor | None) -> None:
        if s is None:
            self.register_buffer("inv_s", None)
            w = self.w0
        else:
            ss = s.to(self.w0.device).float().reshape(1, -1)
            self.register_buffer("inv_s", (1.0 / ss.reshape(-1)).to(torch.float16))
            w = self.w0 * ss
        if self.w_mode == "block":
            w = q_block(w, self.block)
        elif self.w_mode == "row":
            w = q_row(w)
        self.register_buffer("w", w.to(torch.float16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1]).to(torch.float16)
        if self.inv_s is not None:
            flat = flat * self.inv_s
        if self.x_mode == "block":
            flat = q_block(flat, self.block)
        elif self.x_mode == "row":
            flat = q_row(flat)
        out = flat @ self.w.t()
        if self.bias is not None:
            out = out + self.bias
        return out.view(*shape[:-1], self.out_features)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=320)
    ap.add_argument("--calib", type=int, default=16)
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

        ref = logits()

        xmax: dict[str, torch.Tensor] = {}
        hooks = []

        def make_hook(name: str):
            def hook(mod, inp, _out):
                x = inp[0].detach().float()
                v = x.abs().amax(dim=tuple(range(x.dim() - 1)))
                xmax[name] = v if name not in xmax else torch.maximum(xmax[name], v)
            return hook

        for name, mod in eng.model.named_modules():
            if isinstance(mod, torch.nn.Linear):
                hooks.append(mod.register_forward_hook(make_hook(name)))
        for i in range(args.calib):
            eng.prefill(i, prompts[i], 0, blocks[i])
        for h in hooks:
            h.remove()

        sims: dict[str, SimLinear] = {}

        def replace(module: torch.nn.Module, prefix: str = "") -> None:
            for name, child in list(module.named_children()):
                key = prefix + name
                if isinstance(child, torch.nn.Linear):
                    sim = SimLinear(child).to(child.weight.device)
                    setattr(module, name, sim)
                    sims[key] = sim
                else:
                    replace(child, key + ".")

        replace(eng.model)
        eng._qkv_w = [None] * len(eng.model.model.layers)

        sm = {}
        for name in sims:
            if name in xmax:
                wmax = sims[name].w0.abs().amax(dim=0).clamp_min(1e-5)
                s = xmax[name].clamp_min(1e-5).pow(0.5) / wmax.pow(0.5)
                s = s.clamp(1e-3, 1e3)
                sm[name] = s / s.mean()

        def set_plan(alpha: bool, w_mode: str, x_mode: str,
                     fp16: set[str] | frozenset[str] = frozenset()) -> None:
            for name, sim in sims.items():
                key = name.split(".")[-1]
                sim.set_smooth(sm.get(name) if alpha else None)
                if key in fp16:
                    sim.w_mode = sim.x_mode = "none"
                else:
                    sim.w_mode, sim.x_mode = w_mode, x_mode

        def report(tag: str) -> None:
            c = logits()
            rel = float((c - ref).norm() / ref.norm())
            top1 = float((c.argmax(-1) == ref.argmax(-1)).float().mean())
            i8 = torch.topk(c, 5, -1).indices
            i16 = torch.topk(ref, 5, -1).indices
            top5 = float((i8.unsqueeze(-1) == i16.unsqueeze(1)).any(-1).float().mean())
            print(f"{tag:<34} rel {rel:.5f} | top-1 {top1 * 100:5.1f}% | top-5 {top5 * 100:5.1f}%")

        set_plan(True, "row", "row")
        report("per-token / per-channel, alpha")
        set_plan(True, "block", "block")
        report("block128 W + block128 A, alpha")
        set_plan(False, "block", "block")
        report("block128 W + block128 A, no smooth")
        set_plan(True, "block", "block", {"down_proj"})
        report("block128 + down_proj fp16")
        set_plan(True, "block", "block", {"down_proj", "lm_head"})
        report("block128 + down & head fp16")
        set_plan(True, "block", "row")
        report("W block128 / A per-token, alpha")
        set_plan(True, "row", "block")
        report("W per-channel / A block128, alpha")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
