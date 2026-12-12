#!/usr/bin/env bash
# 跑 pyright（workspace p6），把结果落到 /tmp/py6.json，再打印汇总
set -uo pipefail
WC="/mnt/c/Users/何俊杰/Documents/deepseek-harness/default-workspace/p6"
cd "$WC" || exit 1
export npm_config_registry=https://registry.npmmirror.com
npx --yes pyright@1.1.390 --pythonpath "$HOME/.venvs/torch/bin/python" --outputjson > /tmp/py6.json 2>/dev/null
"$HOME/.venvs/torch/bin/python" "$WC/_w128_group.py"
echo
"$HOME/.venvs/torch/bin/python" "$WC/_w128_warn.py"
