#!/usr/bin/env bash
# _w33_run.sh —— 同步后判定 prefill 的 32 ms 是 CPU 派发还是 GPU 计算。
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
bash "$HERE/_w0_cp.sh" || exit 1
cd "$HOME/projects/p6" || exit 1
M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
~/.venvs/torch/bin/python _w33_cpu_check.py --model "$M" 2>&1 | grep -v "Loading weights"
