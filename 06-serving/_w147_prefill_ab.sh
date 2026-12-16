#!/usr/bin/env bash
set -uo pipefail
bash /mnt/c/Users/何俊杰/Documents/deepseek-harness/default-workspace/p6/_w0_cp.sh >/dev/null 2>&1 || true
M=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/ | head -1)
cd ~/projects/p6
~/.venvs/torch/bin/python _p122_prefill_ab.py --model "$M" "$@"
