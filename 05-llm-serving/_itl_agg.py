#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""_itl_agg.py —— 聚合 _itl_probe.py 的 JSON 行，出"带误差棒的 ITL(B)"。

做四件事：
  1) 每个 batch 取 3 次独立进程的中位数，报 min/max 与相对展幅（这就是误差棒）；
  2) 对 (batch, 中位步时) 做最小二乘，给出斜率、截距、逐格残差；
  3) 由斜率反解**等效带宽**（每行 KV 字节 / 斜率），并说明它是等效值不是峰值；
  4) 由截距与权重字节反解**每步固定成本** c0；同时给出"总字节 / 实测步时"的
     有效带宽，用来判断这一步到底有没有被带宽压满。
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict

W_MB = 942.0        # 权重（Qwen2.5-0.5B FP16）
KV_MB = 7.875       # 每行 KV（640 token × 12,288 B）
PEAK = 334.0        # 本卡实测峰值带宽 GB/s


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/itl.jsonl"
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("{"):
                recs.append(json.loads(line))
    if not recs:
        print("没有数据")
        return 1

    by_b: dict[int, list[dict]] = defaultdict(list)
    for r in recs:
        by_b[r["batch"]].append(r)

    pts: list[tuple[int, float, float, float]] = []
    print(f"{'batch':>6} {'中位 ITL':>10} {'min':>8} {'max':>8} {'展幅':>7} "
          f"{'tok/s':>9} {'峰值显存':>10} {'有效带宽':>9}")
    print("-" * 86)
    for B in sorted(by_b):
        rs = by_b[B]
        itls = [r["itl_ms"] for r in rs]
        med = statistics.median(itls)
        lo, hi = min(itls), max(itls)
        tps = B * 1000 / med
        peak_mb = max(r["peak_mb"] for r in rs)
        eff = (W_MB + KV_MB * B) / med          # MB / ms == GB/s
        pts.append((B, med, lo, hi))
        print(f"{B:>6} {med:>10.3f} {lo:>8.3f} {hi:>8.3f} "
              f"{(hi - lo) / med * 100:>6.1f}% {tps:>9.1f} {peak_mb:>9.0f}MB {eff:>8.1f}")

    # ---- 最小二乘 ----
    n = len(pts)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else 0.0
    icept = my - slope * mx

    print()
    print(f"拟合：ITL(B) = {icept:.3f} + {slope:.5f} · B     （{n} 个点）")
    print(f"{'batch':>6} {'实测':>9} {'拟合':>9} {'残差':>8} {'相对':>8}")
    print("-" * 46)
    for B, med, _lo, _hi in pts:
        pred = icept + slope * B
        print(f"{B:>6} {med:>9.3f} {pred:>9.3f} {pred - med:>+8.3f} "
              f"{(pred - med) / med * 100:>+7.2f}%")

    print()
    if slope > 0:
        bw_eff = KV_MB / slope
        c0 = icept - W_MB / bw_eff
        print(f"斜率 {slope * 1000:.2f} 微秒/行  →  等效带宽 {bw_eff:.1f} GB/s"
              f"（峰值 {PEAK:.0f}，占 {bw_eff / PEAK * 100:.0f}%）")
        print(f"截距 {icept:.3f} ms  −  权重项 {W_MB / bw_eff:.3f} ms"
              f"  =  每步固定成本 c0 ≈ {c0:.3f} ms")
        print(f"权重地板（按峰值算）{W_MB / PEAK:.2f} ms；"
              f"按等效带宽算 {W_MB / bw_eff:.2f} ms")
    else:
        print(f"斜率 {slope * 1000:.2f} 微秒/行为负或零 → 步时不随 batch 增长，"
              f"字节模型不成立（这一步是固定成本主导，不是带宽主导）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
