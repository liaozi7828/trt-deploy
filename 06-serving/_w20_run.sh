#!/usr/bin/env bash
# _w20_run.sh -- 粒度 × 标定样本长度 × 安全系数，四组对照
set -u
cd "$(dirname "$0")" || exit 1
PY=~/.venvs/torch/bin/python
M=${M:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775}

for cfg in "short 1.0" "long 1.0" "short 1.5" "long 1.5"; do
  set -- $cfg
  echo "########## calib=$1  margin=$2 ##########"
  $PY _w20_gran.py --model "$M" --calib "$1" --margin "$2" 2>&1 \
    | grep -v "Loading weights" | tail -14
  echo
done
