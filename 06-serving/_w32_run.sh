#!/usr/bin/env bash
# _w32_run.sh —— 同步 p6 到 WSL 后，测 p6 自己 prefill 的 F 与 c。
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
bash "$HERE/_w0_cp.sh" || exit 1
cd "$HOME/projects/p6" || exit 1
M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
[ -d "$M" ] || { echo "模型目录不存在: $M"; exit 1; }
~/.venvs/torch/bin/python _w32_prefill_F.py --model "$M" 2>&1 | grep -v "Loading weights"
