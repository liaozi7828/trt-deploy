#!/usr/bin/env bash
# 第 4 步：真引擎压测（开环 + 闭环）与到达率扫描
set -u
WC=$(ls -d /mnt/c/Users/*/Documents/deepseek-harness/default-workspace | head -1)
cp -r "$WC/p6/." "$HOME/projects/p6/" || exit 1
cd "$HOME/projects/p6" || exit 1
PY="$HOME/.venvs/torch/bin/python"
M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
LOG=/tmp/p6_server4.log
GRAPH_FLAG="${GRAPH_FLAG:-}"
echo "### 服务端参数：num-blocks=2048 max-running=16 prefill=1024 ${GRAPH_FLAG:-（无图，eager）}"

pkill -f "server.py --model" 2>/dev/null
for _ in $(seq 1 20); do curl -sf localhost:8000/healthz >/dev/null 2>&1 || break; sleep 0.5; done
pkill -9 -f "server.py --model" 2>/dev/null
sleep 1

: > "$LOG"
"$PY" -u server.py --model "$M" --num-blocks 2048 --max-running 16 --max-prefill-tokens 1024 $GRAPH_FLAG --port 8000 >>"$LOG" 2>&1 &
SPID=$!
for _ in $(seq 1 180); do curl -sf localhost:8000/healthz >/dev/null 2>&1 && break; sleep 1; done
grep -E "预热完成" "$LOG" || { echo "!! 没起来"; tail -20 "$LOG"; exit 1; }

echo "=== 开环 qps=4（32 条，prompt 64，max_new 32） ==="
"$PY" client.py --url http://127.0.0.1:8000 --open-loop --qps 4 --requests 32 --max-new 32 --prompt-len 64

echo; echo "=== 开环 qps=16（64 条）—— 应该开始排队 ==="
"$PY" client.py --url http://127.0.0.1:8000 --open-loop --qps 16 --requests 64 --max-new 32 --prompt-len 64

echo; echo "=== 闭环 concurrency=8（64 条） ==="
"$PY" client.py --url http://127.0.0.1:8000 --closed-loop --concurrency 8 --requests 64 --max-new 32 --prompt-len 64

echo; echo "=== /metrics 收尾 ==="
curl -s localhost:8000/metrics | grep -E "^serving_(requests_total|tokens_persec|ttft_p50|ttft_p99|itl_p50|e2e_p50|e2e_p99|queue_p50|queue_p95|step_ms_count)"

kill -TERM $SPID 2>/dev/null; wait $SPID 2>/dev/null
echo "=== 关停 ==="; tail -3 "$LOG"
