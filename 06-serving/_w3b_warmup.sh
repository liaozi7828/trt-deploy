#!/usr/bin/env bash
# 第 3b 步：验证 warmup 生效（TTFT 应该从 ~390ms 掉到几十 ms）
set -u
cd "$HOME/projects/p6" || exit 1
PY="$HOME/.venvs/torch/bin/python"
M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
LOG=/tmp/p6_server2.log

pkill -f "server.py --model" 2>/dev/null
for _ in $(seq 1 20); do curl -sf localhost:8000/healthz >/dev/null 2>&1 || break; sleep 0.5; done
pkill -9 -f "server.py --model" 2>/dev/null
sleep 1

: > "$LOG"
"$PY" -u server.py --model "$M" --num-blocks 2048 --max-running 16 --port 8000 >>"$LOG" 2>&1 &
SPID=$!
for _ in $(seq 1 120); do curl -sf localhost:8000/healthz >/dev/null 2>&1 && break; sleep 1; done
echo "=== 预热日志 ==="
grep -E "预热|Uvicorn running" "$LOG" || tail -20 "$LOG"

echo "=== 连发 5 条相同的非流式请求（TTFT 应该稳定在几十 ms） ==="
for i in 1 2 3 4 5; do
  curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"qwen","stream":false,"max_tokens":20,"messages":[{"role":"user","content":"你好"}]}' \
    | "$PY" -c 'import json,sys; d=json.load(sys.stdin); print(f"req TTFT={d[\"ttft_ms\"]:.1f}ms e2e={d[\"e2e_ms\"]:.1f}ms toks={d[\"usage\"][\"completion_tokens\"]}")'
done

echo "=== /metrics 分位 ==="
curl -s localhost:8000/metrics | grep -E "^serving_(ttft_p50|ttft_p99|itl_p50|e2e_p50)?"

kill -TERM $SPID 2>/dev/null; wait $SPID 2>/dev/null
echo "=== 关停日志 ==="; tail -4 "$LOG"
