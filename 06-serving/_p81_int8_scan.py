"""端到端扫 max_running：fp16 vs int8，同一进程、同一份负载，找 int8 的算力收益在哪一档消失。

为什么一个进程跑两臂：int8 是破坏性的（`nn.Linear` 被替换），换回来只能重建引擎，
所以同一个进程内只能"先 fp16、后 int8"；为了压掉"首臂偏快 ~3.5%"的顺序偏差，
**逐档交替顺序**（192 fp16 先、256 int8 先、384 fp16 先、512 int8 先），取对称的一对来比。

每档除了端到端 tok/s，还量一次 `decode` 一步的紧循环（staging + replay + tolist），
好把"端到端"和"一步"分开看：int8 的收益如果只出现在一步里，端到端就会被别的东西吃掉。

用法：
    python _p81_int8_scan.py --model $M --rows-list 192,256,384,512 --output-len 128
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from _p23_scale import OUT_DIR, calibrate, parse_ints, parse_sizes_wide, run_one  # noqa: E402


def build(model: str, args, sizes: tuple[int, ...], use_int8: bool):
    from engine import PagedEngine

    eng = PagedEngine(model, num_blocks=args.num_blocks, block_size=args.block_size,
                      max_rows=args.max_rows)
    if use_int8:
        sm = (eng.calibrate_int8(list(range(1000, 1000 + args.prompt_len)), alpha=args.alpha)
              if args.alpha > 0 else None)
        eng.enable_int8(layers=True, head=args.head_int8,
                        keep=tuple(s for s in args.keep.split(",") if s), smooth=sm)
    eng.enable_compile_decode()
    eng.capture(sizes)
    return eng


def bench_step(eng, rows: int, ctx: int, iters: int = 20) -> float:
    # 与 run_one 的负载对齐：每行 ctx+1 个 token 的 KV，起步要有一块给新 token
    per_row = -(-(ctx + 8) // eng.block_size)
    need = rows * per_row
    if need > eng.nb:
        raise RuntimeError(f"块不够：{rows} 行 × {per_row} = {need} > 池 {eng.nb}")
    blocks = [[i * per_row + j for j in range(per_row)] for i in range(rows)]
    toks = [100] * rows
    pos = [ctx] * rows
    for _ in range(3):
        eng.decode(list(range(rows)), toks, pos, blocks)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        eng.decode(list(range(rows)), toks, pos, blocks)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows-list", default="192,256,384,512")
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--shared", type=int, default=192)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--num-blocks", type=int, default=0)
    ap.add_argument("--graph-step-high", type=int, default=32)
    ap.add_argument("--prefill-batch", type=int, default=16)
    ap.add_argument("--prefill-tokens", type=int, default=4096)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--keep", default="o_proj,down_proj")
    ap.add_argument("--head-int8", action="store_true",
                    help="默认 head 留 fp16（量化 head 会掉 6 个点 top-1）")
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--peak", type=float, default=33.7)
    ap.add_argument("--tag", default="int8_scan")
    ap.add_argument("--arms", choices=["both", "fp16", "int8"], default="both",
                    help="单臂模式：内存不够时分开跑（跨进程只作量级参考）")
    ap.add_argument("--rounds", type=int, default=1)
    args = ap.parse_args()

    rows_list = parse_ints(args.rows_list)
    args.max_rows = max(rows_list)
    # 块预算要覆盖两处：端到端（prompt+output）与紧循环（ctx+8 再取整），取大的
    per_req = max(-(-(args.prompt_len + args.output_len) // args.block_size),
                  -(-(args.prompt_len + args.output_len + 8) // args.block_size))
    if args.num_blocks <= 0:
        args.num_blocks = -(-(per_req * args.max_rows) // 1024) * 1024

    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.cache_size_limit = 64

    from _p2_sched import GpuSampler
    from runtime import RuntimeConfig, ServingRuntime

    from transformers import AutoConfig
    mcfg = AutoConfig.from_pretrained(args.model)
    h, ff, nl = mcfg.hidden_size, mcfg.intermediate_size, mcfg.num_hidden_layers
    args.n_body = nl * (4 * h * h + 3 * h * ff)
    args.n_head = mcfg.vocab_size * h

    sizes = tuple(parse_sizes_wide(args.max_rows, args.graph_step_high))
    cal_best = calibrate()
    print(f"num_blocks {args.num_blocks}，图 {len(sizes)} 张，参照算力 {cal_best:.1f} TFLOP/s")
    print(f"{'行数':>4} {'臂':>4} {'tok/s':>9} {'一步 ms':>8} {'步内 TFLOP/s':>12} "
          f"{'TTFT p50':>9} {'紧循环 ms':>9}")

    results: list[dict] = []
    for rows in rows_list:
        order = (False, True) if (rows // 64) % 2 == 0 else (True, False)
        if args.arms == "fp16":
            order = (False,)
        elif args.arms == "int8":
            order = (True,)
        pair: dict[str, dict] = {}
        for use_int8 in order:
            tag = "int8" if use_int8 else "fp16"
            cal = calibrate()
            t_build = time.perf_counter()
            eng = build(args.model, args, sizes, use_int8)
            build_s = time.perf_counter() - t_build
            r = run_one(eng, args, rows, RuntimeConfig, ServingRuntime, GpuSampler,
                        cal=cal, cal_best=cal_best)
            step = bench_step(eng, rows, args.prompt_len + args.output_len)
            r.update({"arm": tag, "rows": rows, "build_s": round(build_s, 1),
                      "tight_step_ms": round(step, 3)})
            print(f"{rows:>4} {tag:>4} {r['tok_s']:>9.1f} {r['step_ms_median']:>8.2f} "
                  f"{r['decode_tflops']:>12.2f} {r['ttft_p50_ms']:>9.1f} {step:>9.3f}")
            results.append(r)
            pair[tag] = r
            del eng
            gc.collect()
            torch.cuda.empty_cache()
        if "fp16" in pair and "int8" in pair:
            a, b = pair["fp16"], pair["int8"]
            print(f"     → 端到端 {b['tok_s'] / a['tok_s']:.3f}×  "
                  f"紧循环 {b['tight_step_ms'] / a['tight_step_ms']:.3f}×  "
                  f"（每行每步 {a['tight_step_ms'] / rows * 1000:.1f} → "
                  f"{b['tight_step_ms'] / rows * 1000:.1f} µs）")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{args.tag}.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
