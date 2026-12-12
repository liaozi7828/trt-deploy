#!/usr/bin/env bash
# 前缀缓存修好之后，复核极限测试那三档（128/192/256 行，_p22_limit）。
set -uo pipefail
cd "$HOME/projects/p6"
M=$(ls -d "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/)
~/.venvs/torch/bin/python _p22_limit.py --model "$M" \
  --rows-list 128,192,256 --tag verify
echo "exit=$?"
