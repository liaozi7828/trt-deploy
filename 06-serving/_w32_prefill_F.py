"""_w32_prefill_F.py —— 把 prefill 的代价拆成"每次固定开销 F"和"每 token 成本 c"。

为什么需要它：
  前面所有关于调度策略的结论（continuous batching 只 +5%、chunked prefill
  切 15 块贵 7 倍）都建立在一个假设上——**prefill 的成本按"调用次数"收，
  不按 token 收**。p5 测得 F ≈ 26 ms（那是 eager + SDPA + HF 的 DynamicCache），
  但 p6 的 prefill 走的是 Triton 分页 kernel，F 的结构变了，**不能再拿 26 ms 套**。

  这个脚本就用 p6 自己的引擎测：

    T_prefill(T) = F + c·T          （单行、T 个 token 一次喂完）

  再做一组"同样 1024 个 token，分成 16 次喂"的对照：

    16 次 = 16F + 1024c             →  F = (t_16 - t_1) / 15

  两个来源互相验证。有了 F 才能回答："prefill 值不值得也进 CUDA Graph"。

用法：
  ~/.venvs/torch/bin/python _w32_prefill_F.py --model "$M"
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch
from transformers import AutoTokenizer

import engine as E

# 造一段足够长的 prompt（>= 1152 token）。内容是随便写的自述，不影响计时。
LOREM = (
    "自动驾驶的感知系统要把摄像头、激光雷达和毫米波雷达的数据对齐到同一个坐标系，"
    "然后在这个统一的空间里做检测、跟踪和预测。推理部署要解决的问题是："
    "把训练好的模型放到车端的算力上，在固定的延迟预算内跑完这一整条链路。"
)


def tokenize_long(tok, need: int) -> list[int]:
    ids: list[int] = []
    while len(ids) < need:
        ids.extend(tok(LOREM, add_special_tokens=False)["input_ids"])
    return ids[:need]


def time_call(fn, repeats: int) -> float:
    """重复 repeats 次，每次一次 sync，返回中位毫秒。"""
    fn()                     # 预热：第一次会付 kernel 首次编译/加载
    torch.cuda.synchronize()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--sizes", default="64,128,256,512,1024")
    args = ap.parse_args()

    bs = 16
    sizes = [int(x) for x in args.sizes.split(",")]

    eng = E.PagedEngine(args.model, num_blocks=4096, block_size=bs,
                        max_rows=16, kv_dtype="fp16")
    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tokenize_long(tok, max(sizes) + bs)
    print(f"模型 {args.model.split('/')[-1]} · block_size {bs} · "
          f"prompt 池 {len(ids)} token")

    def blocks_for(n_tok: int, base: int = 0) -> list[int]:
        need = (n_tok + bs - 1) // bs + 1
        return list(range(base, base + need))

    # ---------- 1) 单次喂 T 个 token：拿 T(T) 曲线 ----------
    print("\n=== 1. 单次 prefill：T 个 token 一次喂完 ===")
    print(f"{'T':>6} {'ms':>9} {'ms/token':>10}")
    curve: dict[int, float] = {}
    for T in sizes:
        bl = blocks_for(T)
        ms = time_call(lambda T=T, bl=bl: eng.prefill(0, ids[:T], 0, bl), args.repeats)
        curve[T] = ms
        print(f"{T:>6} {ms:>9.2f} {ms / T:>10.4f}")

    # ---------- 2) 同样 1024 个 token，分 16 次喂 ----------
    total = 1024
    per = total // 16
    bls = [blocks_for(per, base=i * 64) for i in range(16)]

    def frag16() -> None:
        for i in range(16):
            eng.prefill(0, ids[i * per:(i + 1) * per], 0, bls[i])

    ms_total = time_call(frag16, args.repeats)
    # 同时测"逐次 sync"的单次成本（= 调用方的感知延迟）
    one = time_call(lambda: eng.prefill(0, ids[:per], 0, bls[0]), args.repeats)

    print(f"\n=== 2. 同样 {total} token：1 次喂完 vs 分 16 次 ===")
    print(f"  1 次 × {total}      : {curve[total]:>8.2f} ms")
    print(f"  16 次 × {per}       : {ms_total:>8.2f} ms  "
          f"（每次单独 sync 的中位 {one:.2f} ms）")
    print(f"  倍数              : {ms_total / curve[total]:>8.2f}×")

    # ---------- 3) 解 F 与 c ----------
    # 16 次 = 16F + 1024c，1 次 = F + 1024c  →  15F = 差
    F = (ms_total - curve[total]) / 15.0
    c = (curve[total] - F) / total
    print(f"\n=== 3. 两项模型的参数（p6 的 Triton 分页 prefill）===")
    print(f"  F（每次调用的固定开销）  : {F:>7.2f} ms")
    print(f"  c（每 token 的计算成本） : {c:>7.4f} ms/token")
    print(f"  → 每一块 {per} token 的 prefill 预测: {F + c * per:.2f} ms"
          f"（实测逐次 {one:.2f} ms）")

    # 单调性检查：所有 T 上 T(T) 都应该 ≈ F + c·T
    print("\n=== 4. 模型对整条曲线的拟合残差 ===")
    for T in sizes:
        pred = F + c * T
        print(f"  T={T:>5}  实测 {curve[T]:>7.2f}  预测 {pred:>7.2f}  "
              f"差 {100 * (pred - curve[T]) / curve[T]:>+6.1f}%")

    # ---------- 5) 这些数对"要不要上图"意味着什么 ----------
    print("\n=== 5. 推论 ===")
    print(f"  一次 1024 token 的 prefill 里，固定开销占 {100 * F / curve[total]:.1f}%")
    print(f"  切成 15 块（每块 {1024 // 15} token）后，固定开销变成 "
          f"{15 * F:.0f} ms，占 {100 * 15 * F / (15 * F + 1024 * c):.1f}%")
    print("  → 若把 prefill 也捕获成一张图（形状固定 + 填充到定长），"
          "固定开销从 F 降到 ~1-2 ms 量级，")
    print(f"     则 1024 token 的 prefill 期望 ≈ {1024 * c + 1.5:.1f} ms"
          f"（现在 {curve[total]:.1f} ms）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
