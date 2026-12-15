"""按真实模型形状测 int8 的收益：只测真正被量化的那些线性层，并去掉 Python 派发开销。

引擎里的 decode 一步是 **CUDA Graph 回放**，所以这里也用图捕获来测，才能去掉
Python 侧的 launch/alloc 开销（eager 微基准在 M 小的时候是 launch-bound 的，
会系统性低估 int8 这种"两个 kernel + 两次分配"的路径，`_p80` 与 eager 对不上就是这原因）。

Qwen2.5-0.5B-Instruct：q_proj 896x896、k_proj/v_proj 128x896、gate_proj/up_proj 4864x896
（o_proj 896x896、down_proj 896x4864、lm_head 151936x896 留 fp16，不在这里）。
计时：每个形状都各捕获 fp16 图与 int8 图，**交替 5 轮**各打 500 次回放取中位，抗掉频。
"""

from __future__ import annotations

import statistics
import sys

import torch

from int8_linear import _launch, quant_rows, q_row

# (名字, 输出维度 N, 输入维度 K, 是否在 int8 里被量化)
# o/down 留 fp16（精度/历史决策），列在这里只是为了对照"如果量化会怎样"。
SHAPES = [
    ("q", 896, 896, True),
    ("k", 128, 896, True),
    ("v", 128, 896, True),
    ("o", 896, 896, False),
    ("gate", 4864, 896, True),
    ("up", 4864, 896, True),
    ("down", 896, 4864, False),
]

ITERS = 500
ROUNDS = 5


def capture(fn):
    """把 fn() 捕获成 CUDA Graph（先预热同一组 op，让 allocator 缓存就位）。"""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def replay_ms(g, iters: int = ITERS) -> float:
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def run(m: int) -> None:
    torch.manual_seed(0)
    print(f"=== M={m}（CUDA Graph 回放，{ROUNDS} 轮交替取中位）===")
    names = [s[0] for s in SHAPES]
    med = {n: {"fp16": [], "quant": [], "gemm": [], "int8": []} for n in names}
    f16_run, i8_run = [], []
    for ri in range(ROUNDS):
        tot16 = tot8 = 0.0
        for name, n, k, quantized in SHAPES:
            x = torch.randn(m, k, device="cuda", dtype=torch.float16) * 2
            w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.02
            inv_s = torch.rand(k, device="cuda", dtype=torch.float16) * 1.5 + 0.5
            w8, sw = q_row(w)
            x8, sx = quant_rows(x)

            def full() -> torch.Tensor:
                a8, sa = quant_rows(x * inv_s)
                return _launch(a8, w8, sa, sw)

            gf = capture(lambda: x @ w.t())
            gq = capture(lambda: quant_rows(x))
            gk = capture(lambda: _launch(x8, w8, sx, sw))
            g8 = capture(full)
            t16 = replay_ms(gf)
            tq = replay_ms(gq)
            tk = replay_ms(gk)
            t8 = replay_ms(g8)
            med[name]["fp16"].append(t16)
            med[name]["quant"].append(tq)
            med[name]["gemm"].append(tk)
            med[name]["int8"].append(t8)
            if quantized:
                tot16 += t16
                tot8 += t8
            for g in (gf, gq, gk, g8):
                g.reset()
                del g
        f16_run.append(tot16)
        i8_run.append(tot8)

    print(
        f"{'形状':<7} {'out x in':>13} {'量化':>4} {'fp16':>8} {'行量化':>8} "
        f"{'int8GEMM':>9} {'合计':>8} {'净加速':>7} {'GEMM加速':>8}"
    )
    f16_sum = i8_sum = 0.0
    for name, n, k, quantized in SHAPES:
        t16 = statistics.median(med[name]["fp16"])
        tq = statistics.median(med[name]["quant"])
        tk = statistics.median(med[name]["gemm"])
        t8 = statistics.median(med[name]["int8"])
        if quantized:
            f16_sum += t16
            i8_sum += t8
        print(
            f"{name:<7} {n:>5}x{k:<7} {'int8' if quantized else 'fp16':>4} "
            f"{t16:8.4f} {tq:8.4f} {tk:9.4f} "
            f"{t8:8.4f} {t16 / t8:7.2f} {t16 / tk:8.2f}"
        )
    print(
        f"一层(q+k+v+gate+up) fp16={f16_sum:.4f} ms  int8={i8_sum:.4f} ms  "
        f"净加速={f16_sum / i8_sum:.2f}x"
    )
    print(
        f"24 层同口径      fp16={f16_sum * 24:.3f} ms  int8={i8_sum * 24:.3f} ms  "
        f"省 {(f16_sum - i8_sum) * 24:.3f} ms"
    )
    print(
        f"逐轮整层加速比: " + ", ".join(f"{a / b:.2f}" for a, b in zip(f16_run, i8_run))
    )
    print()


def main() -> None:
    ms = [int(a) for a in sys.argv[1:]] or [192, 512]
    for m in ms:
        run(m)


if __name__ == "__main__":
    main()
