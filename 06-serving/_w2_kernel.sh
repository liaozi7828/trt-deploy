#!/usr/bin/env bash
# 第 2 步：GPU 侧自检（分页 attention / int8 / CUDA Graph / 真模型 token 对拍）
set -u
cd "$HOME/projects/p6" || exit 1
PY="$HOME/.venvs/torch/bin/python"
M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
"$PY" _selftest_kernel.py --model "$M" 2>&1 | grep -v "Loading weights" | tail -60
