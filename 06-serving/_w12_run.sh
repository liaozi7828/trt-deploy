#!/usr/bin/env bash
set -u
WC=$(ls -d /mnt/c/Users/*/Documents/deepseek-harness/default-workspace | head -1)
cp -r "$WC/p6/." "$HOME/projects/p6/" || exit 1
cd "$HOME/projects/p6" || exit 1
M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
"$HOME/.venvs/torch/bin/python" _w12_stepdbg.py --model "$M" 2>&1 | grep -v "Loading weights"
