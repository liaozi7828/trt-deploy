#!/usr/bin/env bash
# 极限吞吐：并发 96/128/192/256 各起一个进程各测一遍（见 _p22_limit.py）。
set -u
cd "$(dirname "$0")"
M=${M:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775}
PY=${PY:-$HOME/.venvs/torch/bin/python}
for R in "$@"; do
  echo "=== rows=$R ==="
  "$PY" -u _p22_limit.py --model "$M" --rows "$R" --output-len "${OUT_LEN:-128}" 2>&1 \
    | grep -E "^[0-9]+ tok/s|^  TTFT|^  行 |Error|Traceback"
done
