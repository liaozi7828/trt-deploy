"""int8 W8A8 的端到端对比：同一进程、同一负载、**含 prefill**（跑 ServingRuntime）。

两件事：
1. `--mode acc`：确定性口径下的精度（先 prefill 写真实 KV，再 decode；fp16 两遍
   rel 必须为 0 才作数，见 `_p64`）。
2. `--mode e2e`：fp16 与 int8 各建一个引擎、各跑一遍 `_p23_scale.run_one`，
   口径与 README §0.6 那串数字完全一致，可以直接对比。

为什么只能"先跑 fp16 再跑 int8"：int8 是**破坏性**的（`nn.Linear` 被替换），换回
去只能重建引擎；所以两臂没法交替，靠同进程 + 同一份负载 + 同一套 `run_one` 控制
漂移，并给出两臂各自的「当前算力」供归一化。

用法：
    python _p75_int8_e2e.py --model $M --mode acc
    python _p75_int8_e2e.py --model $M --mode e2e --rows 192 --output-len 128
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from _p23_scale import OUT_DIR, calibrate, parse_sizes_wide, run_one  # noqa: E402


def calib_prompt(args) -> list[int]:
    return list(range(1000, 1000 + args.prompt_len))


def build(model, args, sizes, use_int8: bool):
    from engine import PagedEngine

    eng = PagedEngine(model, num_blocks=args.num_blocks, block_size=args.block_size,
                      max_rows=args.max_rows)
    if use_int8:
        sm = eng.calibrate_int8(calib_prompt(args), alpha=args.alpha) if args.alpha > 0 else None
        n = eng.enable_int8(layers=True, head=not args.head_fp16,
                            keep=tuple(s for s in args.keep.split(",") if s),
                            smooth=sm)
        print(f"int8：{n} 个 Linear 换掉（head {'fp16' if args.head_fp16 else 'int8'}，"
              f"留下 fp16 {args.keep or '无'}，alpha {args.alpha}）")
    eng.enable_compile_decode()
    eng.capture(sizes)
    return eng


def accuracy(model, args) -> dict:
    """确定性口径：fp16 参考 → int8 → 比 logits 与 top-1。"""
    from engine import PagedEngine

    torch.use_deterministic_algorithms(True)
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
        noise = float((logits() - ref).norm() / ref.norm())
        print(f"fp16 两遍 rel {noise:.8f}（必须 0.00000000，否则这组数不作数）")

        sm = eng.calibrate_int8(calib_prompt(args), alpha=args.alpha) if args.alpha > 0 else None
        n = eng.enable_int8(layers=True, head=not args.head_fp16,
                            keep=tuple(s for s in args.keep.split(",") if s), smooth=sm)
        c = logits()
        rel = float((c - ref).norm() / ref.norm())
        top1 = float((c.argmax(-1) == ref.argmax(-1)).float().mean())
        i8 = torch.topk(c, 5, -1).indices
        i16 = torch.topk(ref, 5, -1).indices
        top5 = float((i8.unsqueeze(-1) == i16.unsqueeze(1)).any(-1).float().mean())
    out = {"mode": "acc", "rows": rows, "ctx": ctx, "int8_layers": n,
           "fp16_noise_rel": noise, "int8_rel": rel,
           "top1": top1 * 100, "top5": top5 * 100,
           "keep": args.keep, "head_fp16": bool(args.head_fp16), "alpha": args.alpha}
    print(f"int8 rel {rel:.5f} | top-1 {top1 * 100:.1f}% | top-5 {top5 * 100:.1f}%")
    return out


def e2e(args) -> list[dict]:
    from _p2_sched import GpuSampler
    from runtime import RuntimeConfig, ServingRuntime

    sizes = parse_sizes_wide(args.max_rows, args.graph_step_high)
    cal_best = calibrate()

    # run_one 要用结构账算 TFLOP/s：24 层 × (4h² + 3h·ff)，head 单算
    from transformers import AutoConfig
    mcfg = AutoConfig.from_pretrained(args.model)
    h, ff, nl = mcfg.hidden_size, mcfg.intermediate_size, mcfg.num_hidden_layers
    args.n_body = nl * (4 * h * h + 3 * h * ff)
    args.n_head = mcfg.vocab_size * h

    out: list[dict] = []
    order = (True, False) if args.int8_first else (False, True)
    for use_int8 in order:
        tag = "int8" if use_int8 else "fp16"
        cal = calibrate()
        eng = build(args.model, args, sizes, use_int8)
        r = run_one(eng, args, args.rows, RuntimeConfig, ServingRuntime, GpuSampler,
                    cal=cal, cal_best=cal_best)
        r["arm"] = tag
        out.append(r)
        del eng
        torch.cuda.empty_cache()

    a, b = (out[1], out[0]) if args.int8_first else (out[0], out[1])
    print(f"\nfp16 {a['tok_s']:.1f} tok/s（一步 {a['step_ms_median']} ms，"
          f"归一 {a['tok_s_norm']}）")
    print(f"int8 {b['tok_s']:.1f} tok/s（一步 {b['step_ms_median']} ms，"
          f"归一 {b['tok_s_norm']}）")
    print(f"int8 / fp16 = {b['tok_s'] / a['tok_s']:.3f}×")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=("acc", "e2e"), default="e2e")
    ap.add_argument("--rows", type=int, default=192)
    ap.add_argument("--ctx", type=int, default=320)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--keep", default="o_proj,down_proj")
    ap.add_argument("--head-fp16", action="store_true")
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--shared", type=int, default=192)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--num-blocks", type=int, default=0)
    ap.add_argument("--graph-step-high", type=int, default=32)
    ap.add_argument("--prefill-batch", type=int, default=16)
    ap.add_argument("--prefill-tokens", type=int, default=4096)
    ap.add_argument("--peak", type=float, default=33.7)
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--tag", default="int8")
    ap.add_argument("--int8-first", action="store_true",
                    help="先跑 int8 臂（两臂没法交替，用换顺序再跑一遍控制漂移）")
    args = ap.parse_args()
    args.max_rows = args.rows
    per_req = -(-(args.prompt_len + args.output_len) // args.block_size)
    if args.num_blocks <= 0:
        args.num_blocks = -(-(per_req * args.max_rows) // 1024) * 1024

    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.cache_size_limit = 64

    if args.mode == "acc":
        out = [accuracy(args.model, args)]
    else:
        from engine import PagedEngine  # noqa: F401  确保 import 顺序与 _p23 一致
        out = e2e(args)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{args.tag}_{args.mode}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
