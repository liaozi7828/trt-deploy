"""GEMM 后端横评：cuBLAS / cuBLASLt / inductor / Triton（+ fp8 作为上限参照）。

测量口径（与之前一致）：
  * 同一个进程、同一批张量；
  * 每轮先标定时钟（2048^3 fp16 matmul，best of 2），记录归一化系数；
  * 每轮各 arm 交替顺序（奇偶轮反转），每轮给每 arm 出 ms，再逐轮配对相除取中位；
  * 每个 arm 先 warmup 若干次再计时（第一次调用不计）；
  * 输出与 cuBLAS 结果比 max|diff|，确保算的是同一件事。

跑法：
    ~/.venvs/torch/bin/python _p90_gemm_libs.py --m 192 --rounds 3
    ~/.venvs/torch/bin/python _p90_gemm_libs.py --m 192 --arms triton --tune
输出：data/gemm_libs.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch
import triton
import triton.language as tl

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
DEV = "cuda"

# 真实形状：名字 -> (K, N)  [out = x(M,K) @ w(N,K).T]
SHAPES: dict[str, tuple[int, int]] = {
    "qkv": (896, 2688),
    "o": (896, 896),
    "gate": (896, 4864),
    "up": (896, 4864),
    "down": (4864, 896),
    "head": (896, 151936),
}
ORDER = ["qkv", "o", "gate", "up", "down", "head"]


@triton.jit
def _mm_kernel(
    A, B, C,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)) % M
    offs_bn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)) % N
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = A + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = B + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        kmask = offs_k[None, :] < K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=kmask, other=0.0)
        b = tl.load(b_ptrs, mask=kmask.trans(), other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = C + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, acc.to(tl.float16), mask=mask)


CONFIGS = [
    (64, 64, 32, 4, 3),
    (64, 64, 64, 4, 3),
    (64, 128, 32, 4, 3),
    (128, 64, 32, 4, 3),
    (128, 128, 32, 8, 3),
    (32, 64, 32, 4, 3),
    (64, 32, 32, 4, 3),
    (32, 32, 32, 4, 3),
    (128, 64, 64, 8, 3),
    (64, 64, 128, 4, 3),
    (128, 32, 64, 4, 4),
    (32, 128, 32, 4, 3),
    (64, 128, 64, 4, 4),
    (128, 128, 64, 8, 3),
]


def triton_mm(x: torch.Tensor, wt: torch.Tensor, cfg) -> torch.Tensor:
    m, k = x.shape
    k2, n = wt.shape
    assert k == k2
    out = torch.empty((m, n), device=x.device, dtype=torch.float16)
    bm, bn, bk, warps, stages = cfg
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    _mm_kernel[grid](
        x, wt, out, m, n, k,
        x.stride(0), x.stride(1),
        wt.stride(0), wt.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, GROUP_M=8,
        num_warps=warps, num_stages=stages,  # pyright: ignore[reportCallIssue]  # triton 启动参数
    )
    return out


def bench(fn, iters: int, reps: int = 3) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    best = float("inf")
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(reps):
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        best = min(best, ev0.elapsed_time(ev1) / iters)
    return best


def calibrate() -> float:
    """2048^3 fp16 matmul 的当前算力（TFLOP/s），用来识别降频。"""
    a = torch.randn(2048, 2048, device=DEV, dtype=torch.float16)
    b = torch.randn(2048, 2048, device=DEV, dtype=torch.float16)
    best = 0.0
    for _ in range(3):
        ms = bench(lambda: a @ b, 5, reps=2)
        best = max(best, 2 * 2048**3 / (ms * 1e-3) / 1e12)
    return best


def make_arm(name, x, w, wt, out_ref, iters, inductor_fn):
    if name == "cublas":
        return lambda: x @ w.t()
    if name == "linear":
        return lambda: torch.nn.functional.linear(x, w)
    if name == "inductor":
        return lambda: inductor_fn(x, w)
    if name == "triton":
        cfg = TRITON_CFG
        return lambda: triton_mm(x, wt, cfg)
    if name == "cublaslt":
        def _f():
            torch.backends.cuda.preferred_blas_library("cublaslt")
            try:
                return x @ w.t()
            finally:
                torch.backends.cuda.preferred_blas_library("cublas")
        return _f
    if name == "fp8":
        xa = x.to(torch.float8_e4m3fn)
        wa = w.t().to(torch.float8_e4m3fn)             # 列主序 (K, N)，_scaled_mm 的要求
        sa = torch.tensor(1.0, device=x.device, dtype=torch.float32)
        sb = torch.tensor(1.0, device=x.device, dtype=torch.float32)
        def _f8():
            return torch._scaled_mm(xa, wa, scale_a=sa, scale_b=sb, out_dtype=torch.float16)
        return _f8
    raise ValueError(name)


TRITON_CFG = (64, 64, 32, 4, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=192)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--arms", default="cublas,linear,triton")
    ap.add_argument("--tune", action="store_true", help="先为每个形状扫一遍 Triton 配置")
    ap.add_argument("--shapes", default=",".join(ORDER))
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()

    global TRITON_CFG
    torch.manual_seed(0)
    arms = [a for a in args.arms.split(",") if a]
    names = [s for s in args.shapes.split(",") if s]

    print(f"torch {torch.__version__}  device {torch.cuda.get_device_name(0)}  M={args.m}")
    try:
        cur = torch.backends.cuda.preferred_blas_library()
        print("preferred_blas_library =", cur)
    except Exception as exc:  # noqa: BLE001
        print("preferred_blas_library 不可用:", exc)

    results: dict = {"m": args.m, "arms": arms, "rounds": [], "shapes": {}, "triton_cfg": {}}
    inductor_fn = None
    if "inductor" in arms:
        def _mm(a, b):
            return a @ b.t()
        inductor_fn = torch.compile(_mm, mode="max-autotune-no-cudagraphs")

    for name in names:
        k, n = SHAPES[name]
        x = torch.randn(args.m, k, device=DEV, dtype=torch.float16)
        w = torch.randn(n, k, device=DEV, dtype=torch.float16)
        wt = w.t().contiguous()
        ref = x @ w.t()
        iters = 10 if name == "head" else 40

        if args.tune and "triton" in arms:
            best_cfg, best_ms = None, float("inf")
            for cfg in CONFIGS:
                try:
                    ms = bench(lambda c=cfg: triton_mm(x, wt, c), max(6, iters // 4), reps=2)
                except Exception as exc:  # noqa: BLE001
                    print(f"  [tune] {name} cfg={cfg} 失败 {type(exc).__name__}: {exc}")
                    continue
                if ms < best_ms:
                    best_cfg, best_ms = cfg, ms
            if best_cfg is None:
                print(f"  [tune] {name} 没有可用配置，跳过 triton")
                arms = [a for a in arms if a != "triton"]
                continue
            TRITON_CFG = best_cfg
            results["triton_cfg"][name] = list(best_cfg)
            print(f"  [tune] {name}: cfg={best_cfg}  {best_ms:.4f} ms")

        fns = {}
        for a in arms:
            fns[a] = make_arm(a, x, w, wt, ref, iters, inductor_fn)
        # 误差检查（第一次调用）
        errs = {}
        for a, f in fns.items():
            try:
                y = f()
                torch.cuda.synchronize()
                errs[a] = float((y.float() - ref.float()).abs().max().item())
            except Exception as exc:  # noqa: BLE001
                errs[a] = f"ERROR {type(exc).__name__}: {exc}"

        per_round: dict[str, list[float]] = {a: [] for a in fns}
        cals = []
        for rnd in range(args.rounds):
            cals.append(calibrate())
            order = list(fns) if rnd % 2 == 0 else list(reversed(list(fns)))
            for a in order:
                ms = bench(fns[a], iters)
                per_round[a].append(ms)
                flops = 2 * args.m * n * k
                print(f"  [{name}] r{rnd} {a:8s} {ms:.4f} ms  {flops / (ms * 1e-3) / 1e12:6.2f} TFLOP/s  cal={cals[-1]:.1f}")

        entry = {"k": k, "n": n, "err": errs, "ms": {}, "tflops": {}, "ratio_vs_cublas": {}}
        base = statistics.median(per_round["cublas"]) if "cublas" in per_round else None
        flops = 2 * args.m * n * k
        for a, xs in per_round.items():
            ms = statistics.median(xs)
            entry["ms"][a] = round(ms, 4)
            entry["tflops"][a] = round(flops / (ms * 1e-3) / 1e12, 2)
            if base:
                entry["ratio_vs_cublas"][a] = round(base / ms, 3)
            entry.setdefault("rounds", {})[a] = [round(v, 4) for v in xs]
        entry["cal_tflops"] = [round(c, 1) for c in cals]
        results["shapes"][name] = entry
        print(f"  => {name}: " + "  ".join(f"{a}={entry['ms'][a]}ms" for a in entry["ms"]))

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"gemm_libs_{args.tag}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
    print("written", path)
    print("total", round(time.time() - T0, 1), "s")


T0 = time.time()

if __name__ == "__main__":
    main()
