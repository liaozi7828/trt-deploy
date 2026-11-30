#!/usr/bin/env bash
# _w14_regress.sh -- full regression after the incremental-prefix change
set -u
cd "$(dirname "$0")"
PY=~/.venvs/torch/bin/python
M=${M:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775}
export M

echo "===== 1/3 纯 Python：块表 / 调度 / 协议 ====="
$PY _selftest.py 2>&1 | tail -6
echo "===== 2/3 运行时：令牌搬移 / TTFT / 取消 ====="
$PY _selftest_runtime.py 2>&1 | tail -6
echo "===== 3/3 GPU：kernel / graph / 真模型 ====="
$PY _selftest_kernel.py --model "$M" 2>&1 | tail -22
