"""最终版 int8 的精度与单 GEMM 速度：分块 scale + SmoothQuant + 混合精度。

用法示例（把 down_proj 留在 fp16）：
    python _p72_int8_final.py --model $M --scope all --alpha 0.5
    python _p72_int8_final.py --model $M --keep down_proj
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402

from engine import PagedEngine  # noqa: E402
from int8_linear import Int8Linear, collect_input_max, count_int8, quantize_linear  # noqa: E402

SHAPES = [
    ("qkv", 512, 2688, 896),
    ("o", 512, 896, 896),
    ("gate", 512, 4864, 896),
    ("up", 512, 4864, 896),
    ("down", 512, 896, 4864),
    ("head", 512, 151936, 896),
]


def bench(fn, iters: int = 20, warm: int = 5) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def time_shapes() -> None:
    from int8_linear import w8a8_mm
    print("\n单 GEMM（M=512，一次前向里每个形状跑一遍）")
    print(f"{'形状':<6} {'fp16 ms':>9} {'int8 分块 ms':>13} {'加速':>6} {'rel':>8}")
    t16 = t8 = 0.0
    for name, m, n, k in SHAPES:
        x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 2
        w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
        ref = x.float() @ w.float().t()
        lin = torch.nn.Linear(k, n, bias=False, device="cuda", dtype=torch.float16)
        with torch.no_grad():
            lin.weight.copy_(w)
        q = Int8Linear(lin)
        got = q(x)
        rel = float((got.float() - ref).norm() / ref.norm())
        a = bench(lambda: x @ w.t())
        b = bench(lambda: q(x))
        t16 += a
        t8 += b
        print(f"{name:<6} {a:9.4f} {b:13.4f} {a / b:6.2f} {rel:8.5f}")
    print(f"合计 {t16:.3f} → {t8:.3f} ms，{t16 / t8:.2f}×")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--ctx", type=int, default=320)
    ap.add_argument("--calib", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--keep", default="down_proj", help="逗号分隔，这些层留在 fp16")
    ap.add_argument("--head", choices=("int8", "fp16"), default="int8")
    ap.add_argument("--time", action="store_true")
    args = ap.parse_args()
    keep = tuple(s for s in args.keep.split(",") if s)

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
        print(f"fp16 两遍 rel {(logits() - ref).norm() / ref.norm():.8f}")

        xmax: dict[str, torch.Tensor] = {}
        hooks = collect_input_max(eng.model, xmax)
        for i in range(args.calib):
            eng.prefill(i, prompts[i], 0, blocks[i])
        for h in hooks:
            h.remove()

        from int8_linear import smooth_scales
        sm = smooth_scales(eng.model, xmax, alpha=args.alpha) if args.alpha > 0 else {}
        n = quantize_linear(eng.model.model, recursive=True, skip=keep,
                            smooth=sm or None, prefix="model.")
        eng._qkv_w = [None] * len(eng.model.model.layers)
        print(f"层内换 int8：{n} 个（留在 fp16：{keep or '无'}，平滑 alpha={args.alpha}）")
        if args.head == "int8":
            eng.model.lm_head = Int8Linear(eng.model.lm_head, sm.get("lm_head"))
            print("LM head 换 int8")
        else:
            print("LM head 留 fp16")

        c = logits()
        rel = float((c - ref).norm() / ref.norm())
        top1 = float((c.argmax(-1) == ref.argmax(-1)).float().mean())
        i8 = torch.topk(c, 5, -1).indices
        i16 = torch.topk(ref, 5, -1).indices
        top5 = float((i8.unsqueeze(-1) == i16.unsqueeze(1)).any(-1).float().mean())
        print(f"int8（{count_int8(eng.model)} 层）rel {rel:.5f} | top-1 {top1 * 100:.1f}% "
              f"| top-5 {top5 * 100:.1f}%")

    if args.time:
        time_shapes()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
