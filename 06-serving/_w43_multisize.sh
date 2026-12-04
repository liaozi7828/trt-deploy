#!/usr/bin/env bash
# 多尺寸图：同步 → 语法 → GPU 自检（含第 10 节）→ 单步对照 → 服务端 c=1/c=8
set -uo pipefail
WC=/mnt/c/Users/何俊杰/Documents/deepseek-harness/default-workspace
P6="$HOME/projects/p6"
PY="$HOME/.venvs/torch/bin/python"
M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
OUT="$HOME/logs"
mkdir -p "$OUT"

echo "===== 0. 同步 ====="
bash "$WC/p6/_w0_cp.sh" 2>&1 | tail -3
cd "$P6"
"$PY" -m py_compile engine.py server.py run_bench.py _selftest_kernel.py _w25b_multisize.py \
    && echo "py_compile ok"

echo
echo "===== 1. GPU 自检（含第 10 节 多尺寸路由） ====="
"$PY" _selftest_kernel.py --model "$M" 2>&1 | grep -E '^===|OK|FAIL|全部通过|失败' | tail -30

echo
echo "===== 2. 单步对照：单尺寸 vs 多尺寸 ====="
"$PY" _w25b_multisize.py --model "$M" 2>&1 | tail -22
