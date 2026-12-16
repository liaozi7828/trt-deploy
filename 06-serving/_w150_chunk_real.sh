#!/usr/bin/env bash
set -uo pipefail
bash /mnt/c/Users/何俊杰/Documents/deepseek-harness/default-workspace/p6/_w0_cp.sh >/dev/null 2>&1 || true
M=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/ | head -1)
cd ~/projects/p6
~/.venvs/torch/bin/python _p121_real_workload.py --model "$M" \
  --requests 64 --qps 8,32 --rounds 2 --max-model-len 2048 \
  --arms int8 --prefill-chunks 0,64,128,256 --no-acc --tag real_chunk > /tmp/p121_real_chunk.log 2>&1
echo "exit=$?"
