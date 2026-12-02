#!/usr/bin/env bash
# _w17_run.sh -- int8 KV: logits-level verdict (precision loss vs real bug)
set -u
cd "$(dirname "$0")"
PY=~/.venvs/torch/bin/python
M=${M:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775}
$PY _w17_logits.py --model "$M" 2>&1 | grep -v "Loading weights" | tail -30
