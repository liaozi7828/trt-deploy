"""扫 M 与隐藏维度：int8 的净收益到底由什么决定（`_p100_int8_scaling.py`）。

上一轮量出 0.5B 模型的 q/k/v/gate/up 整体净加速 1.54×（M=192）；其中 k/v（N=128、K=896）
净加速是亏的（0.63×/0.91×）。一种质疑是"这只是因为 M 小 + 隐藏维 896 小，不具代表性"。
这个脚本把 M（64→2048）和"模型规模"（0.5B → 7B/8B/70B 级的 k/v 形状）分开扫：
同一个 Triton kernel、同样的 CUDA Graph 回放口径、每个格子 3 轮交替取中位。

用法：~/.venvs/torch/bin/python _p100_int8_scaling.py
输出：data/int8_scaling.json
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

from int8_linear import _launch, quant_rows, q_row

OUT = Path(__file__).resolve().parent / "data" / "int8_scaling.json"

# (标签, 输出维 N, 输入维 K, 说明)
CONFIGS = [
    ("kv-0.5b", 128, 896, "Qwen2.5-0.5B 的 k/v（2 个 KV 头）"),
    ("q-0.5b", 896, 896, "Qwen2.5-0.5B 的 q"),
    ("gate-0.5b", 4864, 896, "Qwen2.5-0.5B 的 gate/up"),
    ("kv-7b", 512, 3584, "Qwen2.5-7B 的 k/v（4 个 KV 头 × 128）"),
    ("kv-8b", 1024, 4096, "Llama-3-8B 的 k/v（8 个 KV 头 × 128）"),
    ("kv-70b", 1024, 8192, "70B 级模型的 k/v（8 个 KV 头 × 128）"),
]
MS = [64, 192, 512, 1024, 2048]


def capture(fn):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def replay_ms(g, iters: int) -> float:
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def iters_for(m: int, n: int, k: int) -> int:
    """按 FLOP 估一个调用时长，控制总测量时间（目标每次 ~25–40 ms）。"""
    flops = 2.0 * m * n * k
    est = flops / 25e12 + 6e-6  # 25 TF/s + 固定开销
    return max(20, min(300, int(0.03 / est)))


def grid_ctas(m: int, n: int) -> int:
    bm = 64 if m >= 64 else 16
    bn = 128
    return ((m + bm - 1) // bm) * ((n + bn - 1) // bn)


def bench_cell(m: int, n: int, k: int) -> dict:
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 2
    w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
    inv_s = torch.rand(k, device="cuda", dtype=torch.float16) * 1.5 + 0.5
    w8, sw = q_row(w)
    x8, sx = quant_rows(x)

    def full() -> torch.Tensor:
        a8, sa = quant_rows(x * inv_s)
        return _launch(a8, w8, sa, sw)

    it = iters_for(m, n, k)
    arms = {"fp16": [], "smooth": [], "quant": [], "gemm_ms": [], "int8": []}
    for _ in range(3):
        gf = capture(lambda: x @ w.t())
        gs = capture(lambda: x * inv_s)
        gq = capture(lambda: quant_rows(x))
        gk = capture(lambda: _launch(x8, w8, sx, sw))
        g8 = capture(full)
        arms["fp16"].append(replay_ms(gf, it))
        arms["smooth"].append(replay_ms(gs, it))
        arms["quant"].append(replay_ms(gq, it))
        arms["gemm_ms"].append(replay_ms(gk, it))
        arms["int8"].append(replay_ms(g8, it))
        for g in (gf, gs, gq, gk, g8):
            g.reset()
            del g
    out = {key: statistics.median(v) for key, v in arms.items()}
    out.update({
        "M": m, "N": n, "K": k, "iters": it, "ctas": grid_ctas(m, n),
        "net": out["fp16"] / out["int8"],
        "gemm_ratio": out["fp16"] / out["gemm_ms"],
        "fp16_tflops": 2.0 * m * n * k / (out["fp16"] * 1e9),
        "int8_tflops": 2.0 * m * n * k / (out["int8"] * 1e9),
    })
    del x, w, w8, sw, x8, sx, inv_s
    return out


def tile_sweep(m: int, n: int, k: int) -> list[dict]:
    """小形状的 k/v 换小块（更多 CTA）能不能翻正。"""
    import triton
    from int8_linear import _w8a8_mm

    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 2
    w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
    w8, sw = q_row(w)
    x8, sx = quant_rows(x)
    it = iters_for(m, n, k)
    out = []
    for bm, bn in ((64, 128), (32, 128), (16, 128), (64, 64), (16, 64)):
        if bm == 64:
            bm = 64 if m >= 64 else 16
        c = torch.empty((m, n), device="cuda", dtype=torch.float16)

        def gemm(bm=bm, bn=bn, c=c) -> torch.Tensor:
            grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
            _w8a8_mm[grid](
                x8, w8.t(), c, sx, sw, m, n, k,
                x8.stride(0), x8.stride(1), w8.t().stride(0), w8.t().stride(1),
                c.stride(0), c.stride(1),
                BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=64, GROUP_M=8,
                num_warps=4, num_stages=3,  # pyright: ignore[reportCallIssue]  # triton 启动参数
            )
            return c

        g = capture(gemm)
        t = replay_ms(g, it)
        g.reset()
        del g
        out.append({"bm": bm, "bn": bn, "ctas": triton.cdiv(m, bm) * triton.cdiv(n, bn),
                    "gemm_ms": t})
    return out


def main() -> None:
    result: dict = {"configs": [], "tiles": []}
    print(f"{'配置':<11} {'M':>5} {'N':>5} {'K':>5} {'CTA':>4} "
          f"{'fp16':>8} {'平滑':>8} {'量化':>8} {'int8K':>8} {'合计':>8} {'净':>6} {'K快':>6}")
    for label, n, k, desc in CONFIGS:
        cfg = {"label": label, "N": n, "K": k, "desc": desc, "cells": []}
        for m in MS:
            c = bench_cell(m, n, k)
            cfg["cells"].append(c)
            print(f"{label:<11} {m:>5} {n:>5} {k:>5} {c['ctas']:>4} "
                  f"{c['fp16']:8.4f} {c['smooth']:8.4f} {c['quant']:8.4f} {c['gemm_ms']:8.4f} "
                  f"{c['int8']:8.4f} {c['net']:6.2f} {c['gemm_ratio']:6.2f}", flush=True)
        result["configs"].append(cfg)
        torch.cuda.empty_cache()

    print("\n=== 小块（更多 CTA）：kv-0.5b 在 M=192 和 512 ===")
    for m in (192, 512):
        rows = tile_sweep(m, 128, 896)
        result["tiles"].append({"M": m, "N": 128, "K": 896, "rows": rows})
        for r in rows:
            print(f"M={m:<4} BM={r['bm']:<2} BN={r['bn']:<3} CTA={r['ctas']:<3} "
                  f"gemm={r['gemm_ms']:.4f} ms")
        torch.cuda.empty_cache()

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
