"""最优 int8 配置一步里各块占多少：把 Linear / Int8Linear 换成零输出做消融（`_p118_int8_share.py`）。

同 `_p91_gemm_share.py`（fp16 版）的坑一样：decode 是 CUDA Graph 回放，必须在 capture
之前打桩、每个变体各建一台引擎；每次计时前标定算力、按算力归一化。

变体：
  full          完整 int8 配置（keep=o/down/k/v、head=fp16、SmoothQuant 融进行量化）
  no_int8       把 Int8Linear（q/gate/up）换成零输出 → 剩下的是 fp16 层 + 非 GEMM
  no_head       只把 lm_head 换成零输出（head 本来就是 fp16）
  residual_only 所有 Linear + Int8Linear 全部零输出 → 只剩 norm/RoPE/注意力/残差
  full2         复测 full（看同进程漂移）

用法：
    $PY _p118_int8_share.py --model "$M" --rows 192 --ctx 384
输出：data/int8_share.json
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

from int8_linear import Int8Linear

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "int8_share.json"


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


def zero_forward(m: nn.Module):
    out_f = int(m.out_features)  # pyright: ignore[reportArgumentType]

    def fwd(x, _o=out_f):
        return x.new_zeros((*x.shape[:-1], _o))

    return fwd


def apply_patch(eng, int8_only: bool, all: bool, head: bool) -> None:
    if all:
        for layer in eng.model.model.layers:
            for mod in layer.modules():
                if isinstance(mod, (nn.Linear, Int8Linear)):
                    mod.forward = zero_forward(mod)  # pyright: ignore[reportAttributeAccessIssue]
    elif int8_only:
        for layer in eng.model.model.layers:
            for mod in layer.modules():
                if isinstance(mod, Int8Linear):
                    mod.forward = zero_forward(mod)  # pyright: ignore[reportAttributeAccessIssue]
    if head:
        h = getattr(eng.model, "lm_head", None)
        if isinstance(h, (nn.Linear, Int8Linear)):
            h.forward = zero_forward(h)  # pyright: ignore[reportAttributeAccessIssue]


def build(model: str, rows: int, ctx: int, num_blocks: int,
          int8_only: bool, all_gemms: bool, head: bool):
    from engine import PagedEngine
    eng = PagedEngine(model, num_blocks=num_blocks, block_size=16, max_rows=rows)
    # 标定必须在打桩之前（零输出会让 hook 收不到输入）
    sm = eng.calibrate_int8(list(range(1000, 1000 + ctx)), alpha=0.5)
    eng.enable_int8(layers=True, head=False,
                    keep=("o_proj", "down_proj", "k_proj", "v_proj"), smooth=sm)
    apply_patch(eng, int8_only, all_gemms, head)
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
    ap.add_argument("--variants", default="full,no_int8,no_head,residual_only,full2")
    args = ap.parse_args()

    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.cache_size_limit = 64
    rows, ctx = args.rows, args.ctx
    per_row = -(-(ctx + 1) // 16)
    num_blocks = per_row * rows + 1024
    variants = {
        "full": (False, False, False),
        "full2": (False, False, False),
        "no_int8": (True, False, False),
        "no_head": (False, False, True),
        "residual_only": (False, True, False),
    }
    res: dict = {"rows": rows, "ctx": ctx, "variants": {}}
    cal_ref = None

    for tag in args.variants.split(","):
        if tag not in variants:
            raise SystemExit(f"未知变体 {tag}")
        i8, allg, hd = variants[tag]
        t0 = time.perf_counter()
        eng, blocks, toks = build(args.model, rows, ctx, num_blocks, i8, allg, hd)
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
    res["int8_ms"] = round(base - v["no_int8"]["ms_norm"], 3)
    res["head_ms"] = round(base - v["no_head"]["ms_norm"], 3)
    res["all_gemm_ms"] = round(base - v["residual_only"]["ms_norm"], 3)
    res["residual_ms"] = round(v["residual_only"]["ms_norm"], 3)
    res["drift_full"] = round(v["full2"]["ms_norm"] - base, 3)
    print(f"\n一步 {base:.2f} ms（归一）：int8 层 {res['int8_ms']:.2f} / "
          f"head {res['head_ms']:.2f} / 合计 {res['all_gemm_ms']:.2f} / "
          f"其余 {res['residual_ms']:.2f}；full 两次差 {res['drift_full']:.2f} ms")

    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("written", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
