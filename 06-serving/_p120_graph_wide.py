"""宽图尺寸（`wide_graph_sizes`）到底省多少：192 行用 256 图（2 的幂）vs 用 192 图。

`_p23_scale.py` 用 `parse_sizes_wide` 捕获多尺寸图，`server.py` 的 `--graph-step-high`
也接到 `PagedEngine.wide_graph_sizes`；这个脚本只回答一件事：**把 192 行从 256 图
（2 的幂路由）改成 192 图（宽尺寸路由），decode 一步能省多少**。

同进程、两台 fp16 引擎（不量化、不量化编译差别无关：两边都 compile(decode)），交替
三轮，每轮前用 2048³ matmul 标定算力并归一化（这台笔记本的时钟会跳）。
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from engine import PagedEngine
from _p23_scale import OUT_DIR, calibrate

ROW = 192
MAX_ROWS = 256


def build(model: str, ctx: int, sizes: tuple[int, ...]) -> PagedEngine:
    per_row = -(-(ctx + 8) // 16)
    eng = PagedEngine(model, num_blocks=per_row * MAX_ROWS + 128, block_size=16,
                      max_rows=MAX_ROWS)
    eng.enable_compile_decode()
    eng.capture(sizes)
    print(f"  built: {len(eng.graph_sizes)} 张图 "
          f"{list(eng.graph_sizes)}", flush=True)
    return eng


def bench_step(e: PagedEngine, ctx: int, iters: int = 20) -> float:
    per_row = -(-(ctx + 8) // 16)
    blocks = [[i * per_row + j for j in range(per_row)] for i in range(ROW)]
    toks = [100] * ROW
    pos = [ctx] * ROW
    for _ in range(5):
        e.decode(list(range(ROW)), toks, pos, blocks)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        e.decode(list(range(ROW)), toks, pos, blocks)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctx", type=int, default=384)
    ap.add_argument("--rows", type=int, default=192)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tag", default="graph_wide")
    args = ap.parse_args()
    global ROW
    ROW = args.rows

    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.cache_size_limit = 64

    pow2 = PagedEngine.default_graph_sizes(MAX_ROWS)      # 1,2,4,...,128,256
    wide = PagedEngine.wide_graph_sizes(MAX_ROWS, 32)     # 1,2,4,...,64,80,...,256
    print(f"pow2={pow2}\nwide={wide}", flush=True)
    t0 = time.perf_counter()
    eng_route = build(args.model, args.ctx, pow2)   # 192 行 → 路由到 256 图
    print(f"eng_route built in {time.perf_counter() - t0:.1f}s", flush=True)
    t0 = time.perf_counter()
    eng_exact = build(args.model, args.ctx, wide)   # 192 行 → 路由到 192 图
    print(f"eng_exact built in {time.perf_counter() - t0:.1f}s", flush=True)

    print(f"  eng_route 192行命中图: {eng_route._graph_for(ROW)}，"
          f"eng_exact 192行命中图: {eng_exact._graph_for(ROW)}", flush=True)

    rows = []
    for r in range(args.rounds):
        order = (("route", eng_route), ("exact", eng_exact))
        if r % 2:
            order = order[::-1]
        got = {}
        for name, eng in order:
            cal = calibrate()
            ms = bench_step(eng, args.ctx)
            got[name] = {"ms": ms, "cal": cal, "norm": ms * (cal / 30.0)}
            print(f"round {r} {name}: {ms:.3f} ms  cal {cal:.2f}", flush=True)
        rows.append(got)

    ratios = [r["exact"]["ms"] / r["route"]["ms"] for r in rows]
    ratios_norm = [r["exact"]["norm"] / r["route"]["norm"] for r in rows]
    med = sorted(ratios)[len(ratios) // 2]
    med_norm = sorted(ratios_norm)[len(ratios_norm) // 2]
    print(f"\n192 行 exact/route：{ratios}（中位 {med:.3f}），归一 {ratios_norm}（中位 {med_norm:.3f}）")

    out = {"ctx": args.ctx, "pow2": list(pow2), "wide": list(wide),
           "rows": rows, "ratios": ratios, "ratios_norm": ratios_norm,
           "median": med, "median_norm": med_norm}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / f"{args.tag}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
