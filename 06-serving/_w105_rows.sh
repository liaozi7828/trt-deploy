#!/usr/bin/env bash
# 1) _p23 复核 128/256（192 已有 verify 结果）
# 2) 同进程配对 192:8192 vs 512:12288（修掉假命中之后再比一次）
set -x
cd "$HOME/projects/p6" || exit 1
M=$(ls -d "$HOME"/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/ | head -1)
PY="$HOME/.venvs/torch/bin/python"

"$PY" _p23_scale.py --model "$M" --rows-list 128,256 --rounds 2 --tag verify2 > /tmp/p23v2.log 2>&1
echo "p23 exit=$?"

"$PY" _p44_paired_rows.py --model "$M" --prompt-len 256 --output-len 128 --shared 192 \
  --arms 192:8192,512:12288 --rounds 3 > /tmp/p44v2.log 2>&1
echo "p44 exit=$?"
