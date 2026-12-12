"""int8 的精度搜索：alpha（SmoothQuant 强度）× 分组混合精度 × 激活截断。

`_p69` 已经知道误差两半各多少（权重 0.042 / 激活 0.071），激活是大头。这里回答三个
可操作的问题：
  1. 平滑强度 alpha 取多少最好（0.5 / 0.75 / 0.9）；
  2. 哪一组的层最敏感（qkv / o / gate+up / down / lm head），要不要留在 fp16；
  3. 激活量化时把 absmax 截掉一点（clip<1）少丢分辨率的收益有多大。
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from engine import PagedEngine  # noqa: E402

GROUPS = {
    "qkv": ("q_proj", "k_proj", "v_proj"),
    "o": ("o_proj",),
    "gateup": ("gate_proj", "up_proj"),
    "down": ("down_proj",),
    "head": ("lm_head",),
}


class SimLinear(torch.nn.Module):
    # register_buffer 的属性不声明的话，pyright 会推成 `Tensor | Module`，forward 报假错。
    w0: torch.Tensor
    w: torch.Tensor
    wq: torch.Tensor
    inv_s: torch.Tensor | None
    bias: torch.Tensor | None

    def __init__(self, base: torch.nn.Linear):
        super().__init__()
        self.register_buffer("w0", base.weight.detach().float().clone())
        self.bias = None if base.bias is None else base.bias.detach()
        self.out_features = base.out_features
        self.register_buffer("w", self.w0.to(torch.float16))
        self.register_buffer("wq", self.w0.to(torch.float16))
        self.register_buffer("inv_s", None)
        self.mode = "fp16"
        self.clip = 1.0

    def set_smooth(self, s: torch.Tensor | None) -> None:
        if s is None:
            self.inv_s = None
            w = self.w0
        else:
            ss = s.to(self.w0.device).float().reshape(1, -1)
            self.register_buffer("inv_s", (1.0 / ss.reshape(-1)).to(torch.float16))
            w = self.w0 * ss
        sw = (w.abs().amax(dim=1) / 127.0).clamp_min(1e-12)
        w8 = (w / sw[:, None]).round().clamp_(-128, 127)
        self.register_buffer("w", w.to(torch.float16))
        self.register_buffer("wq", (w8 * sw[:, None]).to(torch.float16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1]).to(torch.float16)
        if self.inv_s is not None:
            flat = flat * self.inv_s
        if self.mode in ("a8", "both"):
            amax = flat.abs().amax(dim=-1, keepdim=True).float() * self.clip
            sx = (amax / 127.0).clamp_min(1e-12)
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

        def smooth_of(alpha: float) -> dict[str, torch.Tensor]:
            out = {}
            for name, sim in sims.items():
                if name not in xmax:
                    continue
                wmax = sim.w0.abs().amax(dim=0).clamp_min(1e-5)
                s = xmax[name].clamp_min(1e-5).pow(alpha) / wmax.pow(1.0 - alpha)
                out[name] = s.clamp(1e-3, 1e3) / s.clamp(1e-3, 1e3).mean()
            return out

        def set_plan(alpha: float, hot: set[str] | None = None, clip: float = 1.0,
                     mode: str = "both") -> None:
            sm = smooth_of(alpha)
            for name, sim in sims.items():
                sim.set_smooth(sm.get(name))
                sim.clip = clip
                group = next((k for k, v in GROUPS.items()
                              if any(name.endswith("." + p) or name == p for p in v)), None)
                on = hot is None or group in hot
                sim.mode = mode if on else "fp16"

        def report(tag: str) -> None:
            c = logits()
            rel = float((c - ref).norm() / ref.norm())
            top1 = float((c.argmax(-1) == ref.argmax(-1)).float().mean())
            i8 = torch.topk(c, 5, -1).indices
            i16 = torch.topk(ref, 5, -1).indices
            top5 = float((i8.unsqueeze(-1) == i16.unsqueeze(1)).any(-1).float().mean())
            print(f"{tag:<26} rel {rel:.5f} | top-1 {top1 * 100:5.1f}% | top-5 {top5 * 100:5.1f}%")

        for alpha in (0.5, 0.75, 0.9):
            set_plan(alpha)
            report(f"both alpha={alpha}")
        for clip in (0.95, 0.9):
            set_plan(0.75, clip=clip)
            report(f"both alpha=0.75 clip={clip}")
        set_plan(0.75)
        for grp in GROUPS:
            set_plan(0.75, hot={grp})
            report(f"only {grp}")
        print("--- 只留一组在 fp16、其余量化 ---")
        for grp in GROUPS:
            set_plan(0.75, hot={g for g in GROUPS if g != grp})
            report(f"all-but-{grp} fp16-{grp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
