#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""_itl_plot.py —— 把 /tmp/itl.jsonl 画成三栏图：步时 / 吞吐 / 有效带宽。

图上要能一眼看出两件事：
  1) batch 1→8 步时几乎不变，24 之后才开始涨，128 时涨到 2.3 倍；
  2) 有效带宽全程在 140–180 GB/s，只有峰值 334 的一半 → 这一步没被带宽压满。
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W_MB = 942.0
KV_MB = 7.875
PEAK = 334.0


def main() -> int:
    src = sys.argv[1] if len(sys.argv) > 1 else "/tmp/itl.jsonl"
    dst = sys.argv[2] if len(sys.argv) > 2 else "itl_curve.png"

    recs = [json.loads(l) for l in open(src, encoding="utf-8") if l.startswith("{")]
    by_b = defaultdict(list)
    for r in recs:
        by_b[r["batch"]].append(r)

    bs = sorted(by_b)
    med = [statistics.median([r["itl_ms"] for r in by_b[b]]) for b in bs]
    lo = [min(r["itl_ms"] for r in by_b[b]) for b in bs]
    hi = [max(r["itl_ms"] for r in by_b[b]) for b in bs]
    tps = [b * 1000 / m for b, m in zip(bs, med)]
    eff = [(W_MB + KV_MB * b) / m for b, m in zip(bs, med)]

    fig, ax = plt.subplots(1, 3, figsize=(15.5, 4.6))
    fig.suptitle("Qwen2.5-0.5B FP16, one captured decode step per batch size\n"
                 "3 independent processes per point, each process timed 3 blocks of 32 replays",
                 fontsize=11)

    # ---- 1. 步时 ----
    a = ax[0]
    for b in bs:
        a.scatter([b] * len(by_b[b]), [r["itl_ms"] for r in by_b[b]],
                  s=26, color="#8ab4f8", alpha=0.75, zorder=2, label="single run" if b == bs[0] else None)
    a.plot(bs, med, "-o", color="#1a73e8", lw=2, ms=6, zorder=3, label="median of 3")
    a.errorbar(bs, med, yerr=[[m - l for m, l in zip(med, lo)],
                              [h - m for m, h in zip(med, hi)]],
               fmt="none", ecolor="#1a73e8", capsize=4, lw=1.2, zorder=2)
    a.axhline(W_MB / PEAK, ls="--", color="#d93025", lw=1.2)
    a.text(bs[0], W_MB / PEAK + 0.25, f"weight floor {W_MB / PEAK:.2f} ms (942 MB / 334 GB/s)",
           color="#d93025", fontsize=8.5)
    for b, m in zip(bs, med):
        a.annotate(f"{m:.2f}", (b, m), textcoords="offset points", xytext=(0, 9),
                   ha="center", fontsize=9, color="#1a73e8")
    a.set_xscale("log", base=2)
    a.set_xticks(bs)
    a.set_xticklabels([str(b) for b in bs])
    a.set_xlabel("batch (rows decoded per step)")
    a.set_ylabel("one decode step (ms)")
    a.set_title("Step time: flat to 8, then 2.3x by 128 rows")
    a.grid(alpha=0.25)
    a.legend(fontsize=8, loc="upper left")

    # ---- 2. 吞吐 ----
    a = ax[1]
    a.plot(bs, tps, "-o", color="#188038", lw=2, ms=6)
    for b, t in zip(bs, tps):
        a.annotate(f"{t:,.0f}", (b, t), textcoords="offset points", xytext=(0, 9),
                   ha="center", fontsize=9, color="#188038")
    a.set_xscale("log", base=2)
    a.set_xticks(bs)
    a.set_xticklabels([str(b) for b in bs])
    a.set_xlabel("batch")
    a.set_ylabel("tokens/s")
    a.set_title("Throughput: 169 -> 9,423 tok/s (56x)")
    a.grid(alpha=0.25)
    a.set_ylim(0, max(tps) * 1.18)

    # ---- 3. 有效带宽 ----
    a = ax[2]
    a.bar([str(b) for b in bs], eff, color="#f9ab00", width=0.55)
    a.axhline(PEAK, ls="--", color="#d93025", lw=1.3)
    a.text(-0.4, PEAK - 26, f"measured peak {PEAK:.0f} GB/s", color="#d93025", fontsize=8.5)
    for i, e in enumerate(eff):
        a.annotate(f"{e:.0f}", (i, e), textcoords="offset points", xytext=(0, 4),
                   ha="center", fontsize=9)
    a.set_ylabel("effective bytes/time (GB/s)")
    a.set_xlabel("batch")
    a.set_title("Never bandwidth-bound: 140-180 GB/s of 334")
    a.set_ylim(0, PEAK * 1.12)
    a.grid(alpha=0.25, axis="y")

    fig.text(0.5, 0.005,
             "Effective bandwidth = (942 MB weights + 7.875 MB x batch) / step time. "
             "It stays near half of peak, so the step is overhead-bound, not byte-bound.",
             ha="center", fontsize=8.5, color="#444")

    fig.tight_layout(rect=[0, 0.03, 1, 0.92])
    fig.savefig(dst, dpi=150, bbox_inches="tight")
    print(f"saved {dst}")
    for b, m, t, e in zip(bs, med, tps, eff):
        print(f"  batch {b:>3}: {m:6.3f} ms  {t:8.1f} tok/s  {e:6.1f} GB/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
