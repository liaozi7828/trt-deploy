#!/usr/bin/env bash
# 多尺寸图在服务端的收益：与 vLLM 对比时用的同一份负载（c=1 / c=8 闭环，qps=8 开环）
set -uo pipefail
P6="$HOME/projects/p6"
PY="$HOME/.venvs/torch/bin/python"
M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
OUT="$HOME/logs"
cd "$P6"
export HF_HUB_OFFLINE=1
mkdir -p "$OUT"

pkill -f "server.py --model" 2>/dev/null; sleep 2
setsid nohup "$PY" server.py --model "$M" --port 8000 \
    --num-blocks 2048 --max-running 16 --max-prefill-tokens 1024 --graph \
    > "$OUT/w44_multi.log" 2>&1 < /dev/null &
for _ in $(seq 1 90); do curl -sf http://127.0.0.1:8000/healthz >/dev/null 2>&1 && break; sleep 1; done
grep -E "CUDA Graph|serving 起来" "$OUT/w44_multi.log"

echo "--- 预热 16 条 ---"
"$PY" _w40_vllm_bench.py --base http://127.0.0.1:8000 --protocol ours \
    --mode closed --concurrency 8 --requests 16 --max-new 8 --tag warmup 2>&1 | tail -2

for spec in "c=1:1:32" "c=8:8:64"; do
    tag=${spec%%:*}; rest=${spec#*:}; conc=${rest%%:*}; reqs=${rest#*:}
    echo
    echo "--- 闭环 $tag ---"
    "$PY" _w40_vllm_bench.py --base http://127.0.0.1:8000 --protocol ours \
        --mode closed --concurrency "$conc" --requests "$reqs" --max-new 32 \
        --tag "$tag" 2>&1 | tail -6
done

echo
echo "--- 开环 qps=8 ---"
"$PY" _w40_vllm_bench.py --base http://127.0.0.1:8000 --protocol ours \
    --mode open --qps 8 --requests 64 --max-new 32 --tag "qps=8" 2>&1 | tail -6

echo
curl -s http://127.0.0.1:8000/metrics | grep -E "^serving_(steps_total|itl_p50_seconds|ttft_p50_seconds)"
pkill -f "server.py --model" 2>/dev/null; sleep 1
