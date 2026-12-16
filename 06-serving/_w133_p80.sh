#!/usr/bin/env bash
# _w133_p80.sh -- 修掉 capture 的缩进 bug（多尺寸图只留最后一张）后重跑一步 A/B
set -u
cd "$(dirname "$0")" || exit 1
M=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/ | head -1)
~/.venvs/torch/bin/python _p80_decode_ab.py --model "$M" \
  --keep o_proj,down_proj,k_proj,v_proj > /tmp/p80b.log 2>&1
echo "EXIT=$?"
tail -40 /tmp/p80b.log
