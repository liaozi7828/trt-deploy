#!/usr/bin/env bash
# 跑宽图尺寸实测（192 行：2 的幂图 vs wide_graph_sizes）
set -e
M=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/ | head -1)
cd ~/projects/p6
"$HOME/.venvs/torch/bin/python" -u _p120_graph_wide.py --model "$M" --rows 192 --rounds 3 \
  > /tmp/wide120.log 2>&1
echo EXIT=$?
tail -c 1500 /tmp/wide120.log
