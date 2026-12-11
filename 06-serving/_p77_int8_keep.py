"""int8 的精度/速度取舍：不同 `keep` 组合下 top-1 与一步省多少。

同一进程里每个组合重建一个引擎（int8 是破坏性的），确定性口径（先 prefill 写
真实 KV 再 decode，fp16 两遍 rel 必须为 0）。

用法：
    python _p77_int8_keep.py --model $M
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from engine import PagedEngine

# (名字, 留在 fp16 的子模块, head 是否留在 fp16)
CONFIGS = [
    ("全 int8", (), False),
    ("留 o/down", ("o_proj", "down_proj"), False),
    ("留 o/down + head", ("o_proj", "down_proj"), True),
    ("只留 head", (), True),
    ("只量化 gate/up", ("qkv_proj", "q_proj", "k_proj", "v_proj", "o_proj", "down_proj"), False),
]


def run_one(model: str, args, name: str, keep: tuple[str, ...], head_fp16: bool) -> dict:
    rows, ctx = args.rows, args.ctx
    per_row = -(-(ctx + 8) // 16)
    eng = PagedEngine(model, num_blocks=per_row * rows + 128, block_size=16, max_rows=rows)
    g = torch.Generator().manual_seed(7)
    prompts = [torch.randint(100, 20000, (ctx,), generator=g).tolist() for _ in range(rows)]
    blocks = [[i * per_row + j for j in range(per_row)] for i in range(rows)]
    with torch.no_grad():
        for i in range(rows):
            eng.prefill(i, prompts[i], 0, blocks[i])
        nxt = [p[-1] for p in prompts]
        pos = [ctx] * rows

        def logits() -> torch.Tensor:
            eng.decode(list(range(rows)), nxt, pos, blocks)
            return eng.model(input_ids=eng.ids[:rows], position_ids=eng.pos[:rows],
                             use_cache=False, return_dict=True).logits[:, -1, :].float()

        ref = logits()
        assert float((logits() - ref).norm() / ref.norm()) == 0.0, "fp16 不稳，这组不作数"
        sm = eng.calibrate_int8(list(range(1000, 1000 + args.prompt_len)), alpha=args.alpha)
        n = eng.enable_int8(layers=True, head=not head_fp16,
                            keep=keep, smooth=sm)
        c = logits()
        rel = float((c - ref).norm() / ref.norm())
        top1 = float((c.argmax(-1) == ref.argmax(-1)).float().mean()) * 100
        i8 = torch.topk(c, 5, -1).indices
        i16 = torch.topk(ref, 5, -1).indices
        top5 = float((i8.unsqueeze(-1) == i16.unsqueeze(1)).any(-1).any(-1).float().mean()) * 100
    del eng
    torch.cuda.empty_cache()
    return {"name": name, "keep": list(keep), "head_fp16": head_fp16, "n": n,
            "rel": rel, "top1": top1, "top5": top5}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=320)
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--alpha", type=float, default=0.5)
    args = ap.parse_args()

    torch.use_deterministic_algorithms(True)
    print(f"{'组合':<18} {'Linear':>6} {'rel':>8} {'top-1':>7} {'top-5':>7}")
    for name, keep, head_fp16 in CONFIGS:
        r = run_one(args.model, args, name, keep, head_fp16)
        print(f"{name:<18} {r['n']:>6} {r['rel']:8.4f} {r['top1']:6.1f}% {r['top5']:6.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
