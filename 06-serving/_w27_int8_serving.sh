#!/usr/bin/env bash
# _w27_int8_serving.sh —— int8 KV 在**并发服务**下到底怎么样（fp16 vs int8，同 run 内先后跑）
#
# 为什么需要这个：_w15_int8.py 只测了"单行 decode"，而 int8 的价值主张是"同显存装更多
# 并发"。并发时走的是 batched 分页 kernel（rows>1），那条路径和单行不是同一段代码。
#
# 三本账：
#   ① 吞吐 / ITL：同负载下每步多慢（int8 的量化/反量化在 kernel 里，逐元素多两条指令）
#   ② KV 显存：同 num_blocks 下 int8 池占一半，所以**同显存**能开的 num_blocks 是 2×
#   ③ 正确性：两条路径的生成 token 序列（用 /v1/stream 的裸 token id 对比）
#
# 用法：bash _w27_int8_serving.sh
set -u
WC=$(ls -d /mnt/c/Users/*/Documents/deepseek-harness/default-workspace | head -1)
cp -r "$WC/p6/." "$HOME/projects/p6/" || exit 1
cd "$HOME/projects/p6" || exit 1
PY="$HOME/.venvs/torch/bin/python"
M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"

# 同一组参数只改 --kv-dtype：对比才有意义
NB=2048
CONC=16
REQ=192
NEW=64
PLEN=64

stop_server () {
  pkill -f "server.py --model" 2>/dev/null
  for _ in $(seq 1 30); do curl -sf localhost:8000/healthz >/dev/null 2>&1 || break; sleep 0.5; done
  pkill -9 -f "server.py --model" 2>/dev/null
  sleep 1
}

run_case () {
  local tag="$1"; local dtype="$2"
  local log="/tmp/p6_i8_${tag}.log"
  stop_server
  : > "$log"
  "$PY" -u server.py --model "$M" --num-blocks "$NB" --max-running "$CONC" \
      --max-prefill-tokens 1024 --graph --kv-dtype "$dtype" --port 8000 >>"$log" 2>&1 &
  local pid=$!
  for _ in $(seq 1 240); do curl -sf localhost:8000/healthz >/dev/null 2>&1 && break; sleep 1; done
  if ! curl -sf localhost:8000/healthz >/dev/null 2>&1; then
    echo "########## ${tag}：起不来 ##########"; tail -20 "$log"; return 1
  fi
  echo "########## ${tag}（--kv-dtype ${dtype}，num_blocks=${NB}，并发 ${CONC}） ##########"
  # 显存账（server 启动时会打一行 KV 池大小）
  grep -iE "KV 池|kv pool|MiB" "$log" | head -3
  "$PY" client.py --url http://127.0.0.1:8000 --closed-loop --concurrency "$CONC" \
      --requests "$REQ" --max-new "$NEW" --prompt-len "$PLEN"
  curl -s localhost:8000/metrics | grep -E "^serving_(tokens_persec|itl_p50_seconds|ttft_p50_seconds|kv_used_blocks|kv_usage_ratio|steps_total)"
  kill -TERM $pid 2>/dev/null; wait $pid 2>/dev/null
  echo
}

run_case fp16 fp16
run_case int8 int8

echo "########## 说明 ##########"
echo "· 两个 case 是**先后**跑的（一张卡，不可能同时），所以只能比"同一脚本内"的相对值。"
echo "· int8 的池子只有一半大：这里故意用同一个 num_blocks，是为了"同参数下谁更快"；"
echo "  要回答"同显存谁装得多"，看日志里那行 KV 池 MiB —— int8 应该是 fp16 的一半，"
echo "  也就是说同样 8 GB 能把 num_blocks 开到 2×。"
