#!/usr/bin/env bash
# _w132_smoke.sh -- 真 GPU 上起一次服务（最优版默认配置：int8 权重 + compile + 图 + 宽图尺寸），
# 跑一条 /v1/chat/completions，验证 run_server.sh → server.py → int8 引擎的整条链路。
#
# 用法：bash _w132_smoke.sh
set -u
cd "$(dirname "$0")" || exit 1
M=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/ | head -1)
PORT=8131
LOG=/tmp/smoke132.log
rm -f "$LOG"

echo "== 1. 起服务（MAX_RUNNING=16 NUM_BLOCKS=1024，默认 int8+compile+graph） =="
MODEL="$M" MAX_RUNNING=16 NUM_BLOCKS=1024 PORT=$PORT bash run_server.sh > "$LOG" 2>&1 &
SRV=$!
READY=0
for i in $(seq 1 400); do
  H=$(~/.venvs/torch/bin/python - "$PORT" <<'PY' 2>/dev/null
import sys, urllib.request
try:
    print(urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/healthz", timeout=2).read().decode())
except Exception:
    print("")
PY
)
  case "$H" in *PagedEngine*) READY=1; echo "  第 ${i} 秒就绪：$H"; break;; esac
  if ! kill -0 "$SRV" 2>/dev/null; then echo "  进程提前退出："; tail -30 "$LOG"; exit 1; fi
  sleep 1
done
if [ "$READY" != 1 ]; then
  echo "  400 秒内没就绪"; tail -40 "$LOG"; kill "$SRV" 2>/dev/null; exit 1
fi
grep -E "int8 权重|CUDA Graph" "$LOG" | head -4

echo "== 2. 非流式 chat =="
~/.venvs/torch/bin/python - "$PORT" <<'PY'
import json, sys, urllib.request
req = urllib.request.Request(
    f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions",
    data=json.dumps({"messages": [{"role": "user", "content": "用一句话说明什么是KV cache"}],
                     "max_tokens": 24}).encode(),
    headers={"content-type": "application/json"})
d = json.load(urllib.request.urlopen(req, timeout=120))
print("CONTENT:", d["choices"][0]["message"]["content"].replace("\n", " ")[:120])
print("USAGE:", d["usage"])
print("TIMINGS:", {k: round(v, 2) for k, v in d.get("timings", {}).items()})
PY

echo "== 3. 流式 chat =="
~/.venvs/torch/bin/python - "$PORT" <<'PY'
import json, sys, urllib.request
req = urllib.request.Request(
    f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions",
    data=json.dumps({"messages": [{"role": "user", "content": "1+1=?"}],
                     "max_tokens": 16, "stream": True}).encode(),
    headers={"content-type": "application/json"})
n = 0
with urllib.request.urlopen(req, timeout=120) as r:
    for line in r:
        line = line.decode().strip()
        if line.startswith("data:") and line != "data: [DONE]":
            n += 1
print("STREAM_DATA_LINES:", n)
PY

echo "== 4. /metrics =="
~/.venvs/torch/bin/python - "$PORT" <<'PY'
import sys, urllib.request
t = urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/metrics", timeout=10).read().decode()
print("\n".join(t.splitlines()[:8]))
PY

nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
kill "$SRV" 2>/dev/null
sleep 2
kill -9 "$SRV" 2>/dev/null
echo "== 5. 退出（日志 $LOG） =="
