"""int8 路径的单个 kernel 成本（CUDA Graph 里量，排除 host 派发开销）（`_p119_kernel_floor.py`）。

`_p74` 的微基准是在 Python 循环里 launch，量进去的很大一部分是 host 启动间隔；这里把
100 次同一个 kernel 捕进一张图再回放，只看 GPU 侧每 kernel 的真实耗时，回答：
  - 72 次行量化（q/gate/up ×24）到底花多少 ms；
  - gate/up 共享一次量化能省多少；
  - q 的 bias 加法（24 次）能省多少；
  - 各形状 int8 GEMM 的实际 TF/s。

用法：$PY _p119_kernel_floor.py
输出：data/kernel_floor.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from int8_linear import _launch, quant_rows, q_row

N = 100
M, K = 192, 896
OUT = Path(__file__).resolve().parent / "data" / "kernel_floor.json"


def graph_time(fn, n: int = N, warm: int = 3, reps: int = 5) -> float:
    """把 fn 连续调 n 次捕进一张图，回放 reps 次取中位；返回每次 fn 的 ms。"""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warm):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        g.replay()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0 / n)
    ts.sort()
    return ts[len(ts) // 2]


def main() -> None:
    torch.manual_seed(0)
    x = torch.randn(M, K, device="cuda", dtype=torch.float16) * 2
    inv = torch.rand(K, device="cuda", dtype=torch.float16).uniform_(0.5, 2.0)
    shapes = [("q", 896), ("gate", 4864), ("up", 4864)]
    ws = {name: q_row(torch.randn(n, K, device="cuda", dtype=torch.float16) * 0.02)
          for name, n in shapes}
    x8, sx = quant_rows(x)
    out = {"M": M, "K": K, "n": N, "items": {}}

    t = graph_time(lambda: quant_rows(x))
    out["items"]["quant_rows"] = round(t, 4)
    t = graph_time(lambda: quant_rows(x, inv))
    out["items"]["quant_rows_inv"] = round(t, 4)
    t = graph_time(lambda: quant_rows(x, inv))
    out["items"]["quant_rows_inv2"] = round(t, 4)

    for name, n in shapes:
        w8, sw = ws[name]
        t = graph_time(lambda w8=w8, sw=sw: _launch(x8, w8, sx, sw))
        out["items"][f"gemm_{name}"] = round(t, 4)
        out["items"][f"gemm_{name}_tflops"] = round(2 * M * n * K / (t * 1e-3) / 1e12, 2)

    bias = torch.randn(896, device="cuda", dtype=torch.float16)
    t = graph_time(lambda: x + bias)
    out["items"]["add_bias_192x896"] = round(t, 4)

    wq16 = torch.randn(896, K, device="cuda", dtype=torch.float16)
    t = graph_time(lambda: torch.nn.functional.linear(x, wq16))
    out["items"]["fp16_q"] = round(t, 4)
    wg16 = torch.randn(4864, K, device="cuda", dtype=torch.float16)
    t = graph_time(lambda: torch.nn.functional.linear(x, wg16))
    out["items"]["fp16_gate"] = round(t, 4)

    for k, v in out["items"].items():
        print(f"  {k:24s} {v}")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written", OUT)


if __name__ == "__main__":
    main()
