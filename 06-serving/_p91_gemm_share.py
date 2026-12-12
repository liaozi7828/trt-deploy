"""一步里 GEMM 到底占多少：把 Linear 换成"返回等形状全零"的消融（`_p91_gemm_share.py`）。

注意：decode 一步是 CUDA Graph 回放，**图一旦捕获就不再理 Python 侧的 forward**，
所以必须在 `capture()` 之前打桩，每个变体各建一台引擎。为抗掉频，每个变体
每次计时前都量一次 2048^3 算力，最后按算力归一化再比。

  A  完整前向
  B  所有层内 Linear（q/k/v/o/gate/up/down）换成零输出 → 剩下的就是"非 GEMM"
  C  只把 lm_head 换成零输出
  D  层内 Linear + lm_head 都换成零输出（只剩 norm / RoPE / 注意力 / 残差 / KV 写）

跑法：
    $PY _p91_gemm_share.py --model "$M" --rows 192 --ctx 384
输出：data/gemm_share.json
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "gemm_share.json"


def clock_probe(repeats: int = 2) -> float:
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
    return 2 * 2048 ** 3 / best / 1e12


def bench(fn, iters: int, warm: int = 5) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def zero_forward(m: nn.Linear):
    out_f = m.out_features

    def fwd(x, _o=out_f):
        return x.new_zeros((*x.shape[:-1], _o))

    return fwd


def apply_patch(eng, layer_gemms: bool, head: bool) -> None:
    if layer_gemms:
        for layer in eng.model.model.layers:
            for mod in layer.modules():
                if isinstance(mod, nn.Linear):
                    mod.forward = zero_forward(mod)  # pyright: ignore[reportAttributeAccessIssue]
    if head:
        h = getattr(eng.model, "lm_head", None)
        if h is not None:
            h.forward = zero_forward(h)


def build(model: str, rows: int, num_blocks: int, ctx: int, layer_gemms: bool, head: bool,
          compile_decode: bool = False):
    from engine import PagedEngine

    eng = PagedEngine(model, num_blocks=num_blocks, block_size=16, max_rows=rows)
    apply_patch(eng, layer_gemms, head)
    if compile_decode:
        eng.enable_compile_decode()
    eng.capture((rows,))
    per_row = -(-(ctx + 1) // 16)
    blocks = [[r * per_row + j for j in range(per_row)] for r in range(rows)]
    toks = [500 + (i % 100) for i in range(rows)]
    return eng, blocks, toks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=192)
    ap.add_argument("--ctx", type=int, default=384)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--variants", default="full,no_layer_gemm,no_head,residual_only,full2")
    args = ap.parse_args()

    rows, ctx = args.rows, args.ctx
    per_row = -(-(ctx + 1) // 16)
    num_blocks = per_row * rows + 1024
    variants = {
        "full": (False, False),
        "full2": (False, False),
        "no_layer_gemm": (True, False),
        "no_head": (False, True),
        "residual_only": (True, True),
    }
    res: dict = {"rows": rows, "ctx": ctx, "variants": {}}
    cal_ref = None

    for tag in args.variants.split(","):
        if tag not in variants:
            raise SystemExit(f"未知变体 {tag}")
        lg, hd = variants[tag]
        t0 = time.perf_counter()
        eng, blocks, toks = build(args.model, rows, num_blocks, ctx, lg, hd)
        build_s = time.perf_counter() - t0
        seq = ctx

        def step(e=eng, b=blocks, t=toks, s=seq):
            e.decode(list(range(rows)), t, [s] * rows, b)

        step()
        torch.cuda.synchronize()
        ms_list, cal_list = [], []
        for _ in range(args.reps):
            cal_list.append(clock_probe())
            ms_list.append(bench(step, args.iters))
        ms = statistics.median(ms_list)
        cal = statistics.median(cal_list)
        if cal_ref is None:
            cal_ref = cal
        ms_norm = ms * (cal_ref / cal)
        res["variants"][tag] = {
            "ms": round(ms, 3), "cal": round(cal, 1),
            "ms_norm": round(ms_norm, 3),
            "tok_s": round(rows / (ms * 1e-3), 1),
            "tok_s_norm": round(rows / (ms_norm * 1e-3), 1),
            "build_s": round(build_s, 1),
        }
        print(f"  {tag:14s} {ms:7.3f} ms (归一 {ms_norm:7.3f})  cal={cal:5.1f}  "
              f"{rows / (ms * 1e-3):8.1f} tok/s  build {build_s:.0f}s", flush=True)

        del eng
        gc.collect()
        torch.cuda.empty_cache()

    v = res["variants"]
    base = v["full"]["ms_norm"]
    res["layer_gemm_ms"] = round(base - v["no_layer_gemm"]["ms_norm"], 3)
    res["head_ms"] = round(base - v["no_head"]["ms_norm"], 3)
    res["all_gemm_ms"] = round(base - v["residual_only"]["ms_norm"], 3)
    res["residual_ms"] = round(v["residual_only"]["ms_norm"], 3)
    res["drift_full"] = round(v["full2"]["ms_norm"] - base, 3)
    print(f"\n一步 {base:.2f} ms（归一）：层内 GEMM {res['layer_gemm_ms']:.2f} / "
          f"head {res['head_ms']:.2f} / 合计 {res['all_gemm_ms']:.2f} / 其余 {res['residual_ms']:.2f}；"
          f"full 两次差 {res['drift_full']:.2f} ms")

    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("written", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
