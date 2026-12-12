#!/usr/bin/env bash
# 前缀缓存修好之后，重跑 §0.6 的 48/96/144 三档（_p19_step_host.py，同一份负载按比例放大）。
set -uo pipefail
cd "$HOME/projects/p6"
M=$(ls -d "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/)
for N in 48 96 144; do
  echo "=========== _p19 $N 行 ==========="
  NB=4096
  ~/.venvs/torch/bin/python _p19_step_host.py --model "$M" \
    --requests "$N" --max-running "$N" --num-blocks "$NB" \
    --prompt-len 256 --output-len 64 --out "data/verify_step_host_${N}.json" 2>&1 | tail -8
  echo "exit=$?"
done
