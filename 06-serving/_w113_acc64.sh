#!/usr/bin/env bash
set -e
cd ~/projects/p6
M=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/)
PY=~/.venvs/torch/bin/python

echo "=== acc 64 rows: old keep (o/down) head fp16 ==="
$PY _p75_int8_e2e.py --model "$M" --mode acc --rows 64 \
  --keep o_proj,down_proj --head-fp16 --tag int8_od_acc64

echo "=== acc 64 rows: new keep (o/down/k/v) head fp16 ==="
$PY _p75_int8_e2e.py --model "$M" --mode acc --rows 64 \
  --keep o_proj,down_proj,k_proj,v_proj --head-fp16 --tag int8_qgu_acc64
