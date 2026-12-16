#!/usr/bin/env bash
set -uo pipefail
bash /mnt/c/Users/何俊杰/Documents/deepseek-harness/default-workspace/p6/_w0_cp.sh >/dev/null 2>&1 || true
M=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/ | head -1)
cd ~/projects/p6
~/.venvs/torch/bin/python _p123_real_pair.py --model "$M" --pair base-final \
  --requests 64 --qps 2,8,32 --rounds 2 --tag basefinal > /tmp/p123_basefinal.log 2>&1
echo "exit=$?"
