#!/usr/bin/env bash
# 跑 _p124_prefill_small.py（同进程 fp16 / int8 小 chunk prefill 对拍）
set -u
M=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/)
cd ~/projects/p6
~/.venvs/torch/bin/python _p124_prefill_small.py --model "$M" 2>&1 | tee /tmp/p124_prefill_small.log
