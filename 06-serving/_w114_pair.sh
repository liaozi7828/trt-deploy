#!/usr/bin/env bash
set -e
cd ~/projects/p6
M=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/)
PY=~/.venvs/torch/bin/python
$PY _p114_int8_e2e_pair.py --model "$M" --rounds 2 --head-fp16 --tag int8_pair_hf > /tmp/p114b.log 2>&1
echo "EXIT=0"
