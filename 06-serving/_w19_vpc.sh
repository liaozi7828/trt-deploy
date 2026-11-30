#!/usr/bin/env bash
# _w19_vpc.sh -- V 也做 per-channel 之后的整套回归
#   顺序：kernel 自检 -> 三段隔离 -> 端到端 int8 -> logits 对拍
set -u
cd "$(dirname "$0")" || exit 1
PY=~/.venvs/torch/bin/python
M=${M:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775}

echo "########## 1/4 kernel 自检 ##########"
$PY _selftest_kernel.py 2>&1 | tail -22 || exit 1

echo
echo "########## 2/4 三段隔离 ##########"
$PY _w18_iso.py --model "$M" 2>&1 | grep -v "Loading weights" | tail -14 || exit 1

echo
echo "########## 3/4 端到端 int8 ##########"
$PY _w15_int8.py --model "$M" 2>&1 | grep -v "Loading weights" | tail -30 || exit 1

echo
echo "########## 4/4 prefill logits 对拍 ##########"
$PY _w17_logits.py --model "$M" 2>&1 | grep -v "Loading weights" | tail -12 || exit 1
