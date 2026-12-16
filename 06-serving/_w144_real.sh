#!/usr/bin/env bash
# _w144_real.sh -- 真实负载阶梯（64 条、QPS 2/8/32、6 个臂），跑完写 /tmp/p121_real.log
set -uo pipefail
bash /mnt/c/Users/何俊杰/Documents/deepseek-harness/default-workspace/p6/_w0_cp.sh >/dev/null 2>&1 || true
M=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/ | head -1)
cd ~/projects/p6
~/.venvs/torch/bin/python _p121_real_workload.py --model "$M" \
  --requests 64 --qps 2,8,32 --rounds 1 --max-model-len 2048 \
  --tag real > /tmp/p121_real.log 2>&1
echo "exit=$?"
