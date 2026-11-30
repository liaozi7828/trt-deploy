#!/usr/bin/env bash
# 第 3c 步：先同步 p6（关键！），再验 warmup 是否把首请求成本吃掉
set -u
WC=$(ls -d /mnt/c/Users/*/Documents/deepseek-harness/default-workspace | head -1)
mkdir -p "$HOME/projects/p6"
cp -r "$WC/p6/." "$HOME/projects/p6/" || { echo "!! 同步失败"; exit 1; }
cd "$HOME/projects/p6" || exit 1
PY="$HOME/.venvs/torch/bin/python"
M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
LOG=/tmp/p6_server3.log

grep -q "def warmup" server.py || { echo "!! 同步后仍没有 warmup，退出"; exit 1; }

pkill -f "server.py --model" 2>/dev/null
for _ in $(seq 1 20); do curl -sf localhost:8000/healthz >/dev/null 2>&1 || break; sleep 0.5; done
pkill -9 -f "server.py --model" 2>/dev/null
sleep 1

: > "$LOG"
"$PY" -u server.py --model "$M" --num-blocks 2048 --max-running 16 --port 8000 >>"$LOG" 2>&1 &
SPID=$!
for _ in $(seq 1 180); do curl -sf localhost:8000/healthz >/dev/null 2>&1 && break; sleep 1; done
echo "=== 启动日志（应有“预热完成”） ==="
grep -E "预热|Uvicorn running" "$LOG"

echo; echo "=== 串行 6 条非流式，逐条看 TTFT ==="
"$PY" _w3c_probe.py --n 6 --max-tokens 20

echo; echo "=== 流式 4 条（首帧时间 vs 服务器 ttft） ==="
"$PY" _w3c_probe.py --n 4 --max-tokens 16 --stream

echo; echo "=== /metrics 分位 ==="
curl -s localhost:8000/metrics | grep -E "^serving_(ttft_p50|ttft_p99|itl_p50|e2e_p50|queue_p50|requests_total)"

kill -TERM $SPID 2>/dev/null; wait $SPID 2>/dev/null
echo "=== 关停 ==="; tail -3 "$LOG"
