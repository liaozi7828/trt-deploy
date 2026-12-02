#!/usr/bin/env bash
# 第 3 步（修正版）：先清掉旧进程，再起服务验证
set -u
cd "$HOME/projects/p6" || exit 1
PY="$HOME/.venvs/torch/bin/python"
M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"

echo "=== 先看谁占着 8000 ==="
pgrep -af "server.py" || echo "(没有 server.py 进程)"
pkill -f "server.py --model" 2>/dev/null && echo "已发 SIGTERM 给旧进程"
for _ in $(seq 1 20); do
  curl -sf localhost:8000/healthz >/dev/null 2>&1 || break
  sleep 0.5
done
if curl -sf localhost:8000/healthz >/dev/null 2>&1; then
  echo "!! 端口仍被占用，强行 kill -9"; pkill -9 -f "server.py --model"; sleep 1
fi

LOG=/tmp/p6_server.log
: > "$LOG"
"$PY" server.py --model "$M" --num-blocks 2048 --max-running 16 --port 8000 >>"$LOG" 2>&1 &
SPID=$!
echo "新 server pid=$SPID"

ready=0
for _ in $(seq 1 120); do
  if curl -sf localhost:8000/healthz >/dev/null 2>&1; then ready=1; break; fi
  sleep 1
done
if [ "$ready" != "1" ]; then
  echo "!! 服务没起来，日志尾部："; tail -40 "$LOG"; kill -9 $SPID 2>/dev/null; exit 1
fi

echo "=== /healthz（uptime 必须是新的，< 120s） ==="
curl -s localhost:8000/healthz; echo
echo "=== /（老代码没有这个端点，新代码返回 service 字段） ==="
curl -s localhost:8000/; echo

echo "=== 流式 chat（max_tokens=16，应有多帧 delta.content） ==="
curl -s -N localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen","stream":true,"max_tokens":16,"messages":[{"role":"user","content":"用一句话介绍你自己"}]}' \
  | head -40

echo "=== 非流式 chat（max_tokens=24） ==="
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen","stream":false,"max_tokens":24,"messages":[{"role":"user","content":"你好"}]}'
echo

echo "=== /metrics 关键行 ==="
curl -s localhost:8000/metrics | grep -E "^serving_(requests_total|running|waiting|kv_used_blocks|kv_free_blocks|tokens_persec|ttft_p50|ttft_p99|itl_p50|e2e_p50|step_ms_count)"

kill -TERM $SPID 2>/dev/null
wait $SPID 2>/dev/null
echo "=== 优雅退出：最后 8 行日志 ==="
tail -8 "$LOG"
