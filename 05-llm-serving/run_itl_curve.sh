#!/usr/bin/env bash
# 严谨版步时曲线：5 个 batch × 3 次独立进程，单点单进程（避免进程内状态污染）。
# 产出 /tmp/itl.jsonl，然后聚合 + 出图。
#
# 为什么一个点要开一个新进程：m0f 的教训 —— 同一个 batch=1，
# 在"一次扫完 5 个 batch"的进程里量到 7.68 ms，单独跑是 5.93 ms。
#
# 用法：
#   HF_HUB_OFFLINE=1 bash run_itl_curve.sh
#   然后看 itl_curve.png
set -uo pipefail
cd "$(dirname "$0")" || exit 1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-python}

: > /tmp/itl.jsonl
for B in 1 8 24 48 128; do
  for R in 1 2 3; do
    OUT=$("$PY" -u _itl_probe.py --batch "$B" --prompt-len 512 --max-new 128 \
              --tag "b${B}r${R}" 2>/dev/null | tail -1)
    [ -n "$OUT" ] && echo "$OUT" | tee -a /tmp/itl.jsonl
  done
done

"$PY" -u _itl_agg.py /tmp/itl.jsonl
"$PY" -u _itl_plot.py /tmp/itl.jsonl itl_curve.png
