#!/usr/bin/env bash
# _w134_pair.sh -- 修掉 capture 缩进 bug 后的最终端到端配对（fp16 vs int8 W8A8 最优配置）
set -u
cd "$(dirname "$0")" || exit 1
M=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/ | head -1)
~/.venvs/torch/bin/python _p114_int8_e2e_pair.py --model "$M" \
  --rows 192 --rounds 2 --ctx 320 --alpha 0.5 \
  --keep o_proj,down_proj,k_proj,v_proj --head-fp16 \
  --prompt-len 256 --output-len 128 --shared 192 --block-size 16 --num-blocks 0 \
  --graph-step-high 32 --prefill-batch 16 --prefill-tokens 4096 --peak 33.7 \
  --no-prefix-cache --tag int8_pair_fused > /tmp/pair114.log 2>&1
echo "EXIT=$?"
tail -20 /tmp/pair114.log
