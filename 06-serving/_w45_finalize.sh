#!/usr/bin/env bash
# 收尾：三层回归 → 静态接线 → pyright → 同步
set -uo pipefail
WC=/mnt/c/Users/何俊杰/Documents/deepseek-harness/default-workspace
P6="$HOME/projects/p6"
PY="$HOME/.venvs/torch/bin/python"
M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
export npm_config_registry=https://registry.npmmirror.com

bash "$WC/p6/_w0_cp.sh" 2>&1 | tail -2
cd "$P6"

echo "===== 1. 纯 Python 自检 ====="
"$PY" _selftest.py 2>&1 | tail -2
"$PY" _selftest_runtime.py 2>&1 | tail -2

echo "===== 2. GPU 自检（10 节） ====="
"$PY" _selftest_kernel.py --model "$M" 2>&1 | grep -cE '^  OK'
"$PY" _selftest_kernel.py --model "$M" 2>&1 | tail -2

echo "===== 3. 静态接线 17 项 ====="
"$PY" _w23_check.py 2>&1 | tail -2

echo "===== 4. pyright ====="
# 版本跟着 VSCode 的 Pylance 走（1.1.414 会报 1.1.390 看不见的
#   reportOptionalMemberAccess / reportPrivateImportUsage）
npx --yes pyright@1.1.414 --pythonpath "$PY" 2>&1 | tail -3
