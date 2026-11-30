#!/usr/bin/env bash
# 第 5 步：找吞吐上限（饱和负载），eager vs graph 各一次
set -u
WC=$(ls -d /mnt/c/Users/*/Documents/deepseek-harness/default-workspace | head -1)
cp -r "$WC/p6/." "$HOME/projects/p6/" || exit 1
cd "$HOME/projects/p6" || exit 1
PY="$HOME/.venvs/torch/bin/python"
M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"

run_case () {
  local tag="$1"; shift
  local extra="$*"
  local log="/tmp/p6_sat_${tag}.log"
  pkill -f "server.py --model" 2>/dev/null
  for _ in $(seq 1 20); do curl -sf localhost:8000/healthz >/dev/null 2>&1 || break; sleep 0.5; done
  pkill -9 -f "server.py --model" 2>/dev/null
  sleep 1
  : > "$log"
  "$PY" -u server.py --model "$M" --num-blocks 2048 --max-running 16 \
      --max-prefill-tokens 1024 $extra --port 8000 >>"$log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 180); do curl -sf localhost:8000/healthz >/dev/null 2>&1 && break; sleep 1; done
  echo "########## ${tag}（${extra:-eager}） ##########"
  "$PY" client.py --url http://127.0.0.1:8000 --closed-loop --concurrency 16 \
      --requests 192 --max-new 64 --prompt-len 64
  curl -s localhost:8000/metrics | grep -E "^serving_(tokens_persec|step_ms_count|itl_p50|ttft_p50)"
  kill -TERM $pid 2>/dev/null; wait $pid 2>/dev/null
  echo
}

run_case eager ""
run_case graph "--graph"
