#!/usr/bin/env bash
# 第 6 步：真引擎内置压测（不经过 HTTP）——到达率扫描 + 前缀缓存开/关
set -u
WC=$(ls -d /mnt/c/Users/*/Documents/deepseek-harness/default-workspace | head -1)
cp -r "$WC/p6/." "$HOME/projects/p6/" || exit 1
cd "$HOME/projects/p6" || exit 1
PY="$HOME/.venvs/torch/bin/python"
M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"

echo "########## A. 到达率扫描（graph，长度分布 lognormal 中位 128 / 输出 64） ##########"
"$PY" run_bench.py --engine real --model "$M" --graph \
  --qps 2,4,8,16 --requests 64 --num-blocks 2048 --max-running 16 ...

echo
echo "########## B. 前缀缓存开 vs 关（--shared-prefix 512） ##########"
"$PY" run_bench.py --engine real --model "$M" --graph --qps 4 --requests 32 \
  --shared-prefix 512 --num-blocks 2048 --max-running 16
"$PY" run_bench.py --engine real --model "$M" --graph --qps 4 --requests 32 \
  --shared-prefix 512 --no-prefix-cache --num-blocks 2048 --max-running 16
