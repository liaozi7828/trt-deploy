"""为什么 24 行 × 8k 下 int8 计算反而慢 2.6 倍？逐 kernel 摊开看（`_p99_prof_int8.py`）。

`_p96` 的配对结果：4 行时 int8 快 8%（0.92×），24 行时慢 162%（2.62×），而且清空
CUDA 图（纯 eager）也一样慢 ⇒ 不是"没进图"，是某些 kernel 在小 batch 下变差了。
这个脚本对两种引擎各跑 5 步 decode，用 torch.profiler 按 kernel 名摊开 CUDA 时间。

用法（WSL）：
    ~/.venvs/torch/bin/python _p99_prof_int8.py --model "$M" --rows 24 --ctx 8192
输出：data/prof_int8_r24.{fp16,int8w}.txt + JSON
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from _p23_scale import calibrate, parse_sizes_wide  # noqa: E402
from engine import PagedEngine  # noqa: E402

torch._dynamo.config.recompile_limit = 32
OUT_DIR = Path(__file__).resolve().parent / "data"


def build(model: str, rows: int, num_blocks: int, int8_compute: bool,
          calib_ids: list[int], step_high: int) -> PagedEngine:
    eng = PagedEngine(model, num_blocks=num_blocks, block_size=16, max_rows=rows,
                      kv_dtype="fp16")
    if int8_compute:
        info = eng.calibrate_int8(calib_ids)
        eng.enable_int8(layers=True, head=True, keep=("o_proj", "down_proj"), smooth=info)
    eng.enable_compile_decode()
    sizes = tuple(parse_sizes_wide(rows, step_high))
    for n in sizes:
        bl = [[i * 2, i * 2 + 1] for i in range(n)]
        eng.decode(list(range(n)), [100] * n, [8] * n, bl)
    torch.cuda.synchronize()
    eng.capture(sizes=sizes)
    return eng


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=24)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--graph-step-high", type=int, default=16)
    args = ap.parse_args()

    per_row = -(-(args.ctx + 64) // 16)
    num_blocks = per_row * args.rows + 64
    blocks = [[i * per_row + j for j in range(per_row)] for i in range(args.rows)]
    rids = list(range(args.rows))
    toks = [100] * args.rows
    pos = [args.ctx] * args.rows
    calib_ids = list(range(1000, 3000))

    OUT_DIR.mkdir(exist_ok=True)
    summary = {}
    for arm, int8_compute in (("fp16", False), ("int8w", True)):
        eng = build(args.model, args.rows, num_blocks, int8_compute, calib_ids,
                    args.graph_step_high)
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
            rows_out.append((ev.key[:70], us / 1000.0 / args.iters))
        rows_out.sort(key=lambda x: -x[1])
        step_ms = total / 1000.0 / args.iters

        txt = [f"== {arm}：步均 {step_ms:.2f} ms（{args.rows} 行 ctx {args.ctx}，"
               f"标定算力 {cal:.1f}）=="]
        for name, ms in rows_out[: args.top]:
            txt.append(f"  {ms:8.3f} ms  {name}")
        print("\n".join(txt), flush=True)
        (OUT_DIR / f"prof_int8_r{args.rows}.{arm}.txt").write_text("\n".join(txt),
                                                                  encoding="utf-8")
        summary[arm] = {"step_ms": round(step_ms, 3), "cal": round(cal, 2),
                        "kernels": [{"name": n, "ms": round(m, 3)}
                                    for n, m in rows_out[: args.top]]}
        del eng
        torch.cuda.empty_cache()

    (OUT_DIR / f"prof_int8_r{args.rows}.json").write_text(json.dumps(summary, indent=2),
                                                          encoding="utf-8")
    print("wrote", OUT_DIR / f"prof_int8_r{args.rows}.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
