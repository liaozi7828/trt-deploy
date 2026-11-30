#!/usr/bin/env bash
# _w13_incr.sh —— 增量前缀登记（块写满就进哈希表）的效果验证
#
# 对照口径：同一 qps、同一 seed、同一长度分布，只差 --no-prefix-cache。
# 关键指标不是吞吐，是 prefix_hit_tokens —— 它证明"后来到达的请求真的省了 prefill"。
set -u
cd "$(dirname "$0")"
PY=~/.venvs/torch/bin/python
M=${M:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775}

pgrep -af "server.py --port 8011" | head -3 || true
pkill -f "server.py --port 8011" 2>/dev/null || true

run() {  # $1=名字  $2...=额外参数
  local name=$1; shift
  echo "=== $name ==="
  $PY run_bench.py --engine real --model "$M" --graph \
      --qps 4 --requests 24 --shared-prefix 512 \
      --prompt-median 96 --output-median 32 \
      --max-running 16 --seed 7 "$@" 2>&1 | tail -14
  echo
}

run "prefix_cache=ON " 
run "prefix_cache=OFF" --no-prefix-cache
