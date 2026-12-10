"""最大批量下显存与算力各用了百分之多少。

三个数分开量，别混在一起：
  1. 权重（params * 2 字节）
  2. KV 池（num_blocks * block_size * 2 * h_kv * head_dim * 2 字节）
  3. 其余（激活 + CUDA Graph + cuBLAS 工作区 + 上下文）—— 用 reserved 减前两项
  
算力：一行一次 decode 的 FLOP 取 `_p40` 同口径（ctx=384 时 1.054 GFLOP/行），
拿"256 行、384 行、512 行"三种高度分别算，看有效利用率随行数怎么变。
峰值取本机实测 33.7 TFLOP/s（`profiling/roofline_check.py` 的 fp16 峰值），
同时报 2048³ matmul 当场探针值，避免拿降频时刻的数字当分母。

用法：
    $PY _p42_mem.py --model "$M" --rows 512 --ctx 384
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
FLOP_PER_ROW = 1.054e9   # ctx=384，24 层，0.5B（与 `_p40`/`_p25` 同口径）
PEAK_TFLOPS = 33.7       # 本机 fp16 实测峰值（`profiling/roofline_check.py`）


def gib(n: float) -> float:
    return n / 2 ** 30


def clock_probe(repeats: int = 3) -> float:
    a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    b = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    for _ in range(2):
        a @ b
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        a @ b
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    del a, b
    return 2 * 2048 ** 3 / best / 1e12


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", default="192,256,384,512")
    ap.add_argument("--ctx", type=int, default=384)
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()

    heights = [int(x) for x in args.rows.split(",") if x.strip()]
    max_rows = max(heights)
    bs = 16
    per_row = -(-args.ctx // bs)
    num_blocks = -(-(per_row * max_rows) // 1024) * 1024

    from engine import PagedEngine

    torch.cuda.reset_peak_memory_stats()
    base_free, total = torch.cuda.mem_get_info()
    eng = PagedEngine(args.model, num_blocks=num_blocks, block_size=bs, max_rows=max_rows)
    after_load = torch.cuda.memory_allocated()
    t0 = time.perf_counter()
    eng.capture(tuple(heights))
    cap_s = time.perf_counter() - t0
    after_capture = torch.cuda.memory_allocated()
    peak_capture = torch.cuda.max_memory_allocated()

    # 权重 = 引擎里那个 nn.Module 的参数
    params = 0
    for p in eng.model.parameters():
        params += p.numel() * p.element_size()
    # KV 池：`PagedEngine` 里是 `pool_k` / `pool_v` 两个 list，每层各一块。
    #   之前写成 `k_pool`/`v_pool`，名字反了，于是"没找到"走了下面的形状公式，
    #   而公式漏乘了层数（48），把 2.3 GiB 的池子算成 0.09 GiB。
    kv_pool = 0
    for name in ("pool_k", "pool_v"):
        pools = getattr(eng, name, None)
        if pools is None:
            continue
        if isinstance(pools, torch.Tensor):
            pools = [pools]
        for li, t in enumerate(pools):
            if isinstance(t, torch.Tensor):
                kv_pool += t.numel() * t.element_size()
                if li == 0:
                    print(f"  {name}[0]: {tuple(t.shape)} {t.dtype} "
                          f"{t.numel() * t.element_size() / 2**20:.1f} MiB x {len(pools)} 层")
    if kv_pool == 0:
        hkv = getattr(eng, "n_kv_heads", 2)
        hd = getattr(eng, "head_dim", 64)
        layers = getattr(eng, "num_layers", 24)
        kv_pool = 2 * layers * (num_blocks + 1) * bs * hkv * hd * 2
        print("  [warn] 没找到池属性，按形状公式（含层数与 +1 块）估算")

    probe = clock_probe()
    print(f"\n载入 {after_load / 2**20:.0f} MiB，捕获 {len(eng._graphs)} 张图 {cap_s:.1f} s "
          f"（捕获峰值 {peak_capture / 2**20:.0f} MiB），当场算力 {probe:.1f} TFLOP/s")

    blocks = {h: [[i * per_row + j for j in range(per_row)] for i in range(h)] for h in heights}
    positions = {h: [args.ctx - 1] * h for h in heights}
    toks = {h: [500 + (i % 100) for i in range(h)] for h in heights}

    rows_out = []
    for h in heights:
        for _ in range(3):
            eng.decode(list(range(h)), toks[h], positions[h], blocks[h])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.iters):
            eng.decode(list(range(h)), toks[h], positions[h], blocks[h])
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / args.iters * 1000.0
        used = torch.cuda.memory_allocated()
        peak = torch.cuda.max_memory_allocated()
        tfl = h * FLOP_PER_ROW / (ms / 1000.0) / 1e12
        rows_out.append({"rows": h, "step_ms": ms, "tflops": tfl,
                         "pct_of_measured": tfl / PEAK_TFLOPS * 100.0,
                         "alloc_gib": gib(used), "peak_gib": gib(peak)})
        print(f"  行 {h:4d}  一步 {ms:8.3f} ms  {tfl:5.2f} TFLOP/s "
              f"= 实测峰值的 {tfl / PEAK_TFLOPS * 100:5.1f}%  "
              f"alloc {gib(used):.2f} GiB  peak {gib(peak):.2f} GiB")

    free, total2 = torch.cuda.mem_get_info()
    reserved = torch.cuda.memory_reserved()
    used_by_driver = (total2 - free)
    other = max(0.0, reserved - params - kv_pool)
    print(f"\n显存账（卡共 {gib(total2):.2f} GiB）：")
    print(f"  权重            {gib(params):7.3f} GiB  {params / total2 * 100:5.1f}%")
    print(f"  KV 池           {gib(kv_pool):7.3f} GiB  {kv_pool / total2 * 100:5.1f}%")
    print(f"  激活+图+工作区  {gib(other):7.3f} GiB  {other / total2 * 100:5.1f}%")
    print(f"  torch 保留合计  {gib(reserved):7.3f} GiB  {reserved / total2 * 100:5.1f}%")
    print(f"  驱动视角已用    {gib(used_by_driver):7.3f} GiB  {used_by_driver / total2 * 100:5.1f}%")
    print(f"  算力（一步）    {rows_out[-1]['tflops']:.2f} / {PEAK_TFLOPS} TFLOP/s "
          f"= {rows_out[-1]['pct_of_measured']:.1f}%（行数 {rows_out[-1]['rows']}）")

    out = HERE / "data" / "mem_scale.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({
        "ctx": args.ctx, "num_blocks": num_blocks, "max_rows": max_rows,
        "peak_tflops": PEAK_TFLOPS, "probe_tflops": probe,
        "total_gib": gib(total2), "weights_gib": gib(params), "kv_pool_gib": gib(kv_pool),
        "other_gib": gib(other), "reserved_gib": gib(reserved),
        "driver_used_gib": gib(used_by_driver), "rows": rows_out,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
