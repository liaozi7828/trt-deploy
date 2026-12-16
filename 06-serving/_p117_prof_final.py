"""最优 int8 配置下一步的 kernel 账（`_p117_prof_final.py`）。

`_p99_prof_int8.py` 是给长上下文 24 行用的（keep=o/down、head=int8）；这里换成
§0.17 采纳的配置（keep=o/down/k/v、head=fp16、SmoothQuant 乘已融进行量化 kernel），
用 torch.profiler 按 kernel 名摊开一步，看 int8 还剩多少"非 GEMM"的时间、下一步往哪砍。

用法（WSL）：
    ~/.venvs/torch/bin/python _p117_prof_final.py --model "$M" --rows 192 --ctx 384
输出：data/prof_final_r{rows}.json + 控制台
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
from _p23_scale import calibrate  # noqa: E402
from engine import PagedEngine  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "data"


def build(model: str, rows: int, ctx: int, num_blocks: int, int8_compute: bool,
          calib_ids: list[int], keep: tuple[str, ...], head_fp16: bool) -> PagedEngine:
    eng = PagedEngine(model, num_blocks=num_blocks, block_size=16, max_rows=rows)
    if int8_compute:
        sm = eng.calibrate_int8(calib_ids, alpha=0.5)
        eng.enable_int8(layers=True, head=not head_fp16, keep=keep, smooth=sm)
    eng.enable_compile_decode()
    # 只捕 3 个尺寸：这个脚本只做 kernel 账，不需要把 parse_sizes_wide 的十几张图全编一遍
    sizes = (64, 128, rows)
    per = -(-(ctx + 8) // 16)
    for n in sizes:
        bl = [[i * per + j for j in range(per)] for i in range(n)]
        eng.decode(list(range(n)), [100] * n, [ctx] * n, bl)
    torch.cuda.synchronize()
    eng.capture(sizes=sizes)
    return eng


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=192)
    ap.add_argument("--ctx", type=int, default=384)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--keep", default="o_proj,down_proj,k_proj,v_proj")
    ap.add_argument("--head-int8", action="store_true")
    args = ap.parse_args()

    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.cache_size_limit = 64
    per_row = -(-(args.ctx + 8) // 16)
    num_blocks = per_row * args.rows + 128
    blocks = [[i * per_row + j for j in range(per_row)] for i in range(args.rows)]
    rids = list(range(args.rows))
    toks = [100] * args.rows
    pos = [args.ctx] * args.rows
    calib_ids = list(range(1000, 1000 + args.ctx))
    keep = tuple(s for s in args.keep.split(",") if s)

    OUT_DIR.mkdir(exist_ok=True)
    summary = {}
    for arm, int8_compute in (("fp16", False), ("int8", True)):
        eng = build(args.model, args.rows, args.ctx, num_blocks, int8_compute,
                    calib_ids, keep, not args.head_int8)
        for _ in range(3):
            eng.decode(rids, toks, pos, blocks)
        torch.cuda.synchronize()
        cal = calibrate()

        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
            for _ in range(args.iters):
                eng.decode(rids, toks, pos, blocks)
            torch.cuda.synchronize()

        rows_out = []
        total = 0.0
        for ev in prof.key_averages():
            us = getattr(ev, "self_device_time_total", 0) or 0
            if us <= 0:
                continue
            total += us
            rows_out.append((ev.key[:80], us / 1000.0 / args.iters))
        rows_out.sort(key=lambda x: -x[1])
        step_ms = total / 1000.0 / args.iters

        print(f"== {arm}：步均 {step_ms:.2f} ms（{args.rows} 行 ctx {args.ctx}，"
              f"标定算力 {cal:.1f}）==", flush=True)
        for name, ms in rows_out[: args.top]:
            print(f"  {ms:8.3f} ms  {name}", flush=True)
        summary[arm] = {"step_ms": round(step_ms, 3), "cal": round(cal, 2),
                        "kernels": [{"name": n, "ms": round(m, 3)}
                                    for n, m in rows_out[: args.top]]}
        del eng
        torch.cuda.empty_cache()

    (OUT_DIR / f"prof_final_r{args.rows}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT_DIR / f"prof_final_r{args.rows}.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
