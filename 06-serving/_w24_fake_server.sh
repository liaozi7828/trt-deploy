#!/usr/bin/env bash
# 用桩引擎把 HTTP 层完整跑一遍（不需要显卡、不需要模型）。
#
# 为什么要单独有这个脚本：真引擎的端到端测试要 1 GB 权重 + GPU，跑一次几十秒；
# 而"HTTP/SSE/指标/优雅退出"这些和模型无关的东西应该能在任何机器上 5 秒验完。
# 它也是 Docker 镜像里唯一能自检的那一半（GPU 那一半在宿主上跑 _selftest_kernel.py）。
#
# 三个接口别搞混（我第一次写这个测试就搞混了，四条断言全红）：
#   /v1/chat/completions        OpenAI 形状；stream=true 时吐 chat.completion.chunk + [DONE]
#   /v1/completions             同上，prompt 是文本
#   /v1/stream                  压测专用：直接收 prompt_ids、吐 token_ids，**不做 detokenize**
# 指标名带单位后缀（_seconds），符合 Prometheus 约定，不是 _ms。
#
# 用法：bash _w24_fake_server.sh
set -u

PORT=${PORT:-8021}
PY=${PY:-$HOME/.venvs/torch/bin/python}
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"

fail=0
chk() {   # chk <期望含有的子串> <实际> <说明>
    if printf '%s' "$2" | grep -q -- "$1"; then
        printf '  ✅ %s\n' "$3"
    else
        printf '  ❌ %s\n     期望含 %s\n     实际 %s\n' "$3" "$1" "$(printf '%s' "$2" | head -c 400)"
        fail=$((fail+1))
    fi
}

echo "=== 0. 清场（上次的残留进程占着端口会让 curl 打到旧代码上） ==="
pkill -f "server.py --engine fake" 2>/dev/null
for _ in $(seq 1 40); do
    ss -ltn 2>/dev/null | grep -q ":$PORT " || break
    sleep 0.1
done
echo "  端口 $PORT 已空闲"

echo "=== 1. 起服务（--engine fake，每步 3 ms） ==="
$PY server.py --engine fake --fake-step-ms 3 --port "$PORT" \
    --num-blocks 64 --max-running 8 --log-level warning > /tmp/fake_srv.log 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT
up=0
for _ in $(seq 1 100); do
    if curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then up=1; break; fi
    sleep 0.1
done
if [ "$up" != 1 ]; then
    echo "  ❌ 起不来，日志："; tail -20 /tmp/fake_srv.log; exit 1
fi
echo "  起来了 pid=$SRV"

echo "=== 2. 健康检查 ==="
h=$(curl -s "http://127.0.0.1:$PORT/healthz")
chk '"ok":true' "$h" "/healthz 报 ok"
chk '"engine":"FakeEngine"' "$h" "/healthz 里能看出跑的是哪个引擎"

echo "=== 3. 非流式 /v1/chat/completions ==="
r=$(curl -s "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'content-type: application/json' \
    -d '{"messages":[{"role":"user","content":"你好"}],"max_tokens":4}')
chk '"assistant"' "$r" "返回 assistant 消息"
chk '"ttft_ms"' "$r" "带 timings.ttft_ms"
chk '"itl_ms"' "$r" "带 timings.itl_ms"
chk '"queue_ms"' "$r" "带 timings.queue_ms"

echo "=== 4. 流式 /v1/chat/completions（OpenAI 形状） ==="
s=$(curl -s -N "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'content-type: application/json' \
    -d '{"messages":[{"role":"user","content":"你好"}],"max_tokens":5,"stream":true}')
chk 'chat.completion.chunk' "$s" "帧是 chat.completion.chunk 形状"
chk 'data: \[DONE\]' "$s" "以 data: [DONE] 收尾"
n=$(printf '%s' "$s" | grep -c 'chat.completion.chunk')
if [ "$n" -ge 2 ]; then echo "  ✅ 至少两帧（实际 $n）"; else echo "  ❌ 帧数 $n"; fail=$((fail+1)); fi

echo "=== 5. 压测接口 /v1/stream（token_ids） ==="
s2=$(curl -s -N "http://127.0.0.1:$PORT/v1/stream" \
    -H 'content-type: application/json' \
    -d '{"prompt_ids":[9,8,7,6],"max_new":5,"n":1}')
chk '"token_ids"' "$s2" "吐的是 token_ids"
chk 'data: \[DONE\]' "$s2" "也以 [DONE] 收尾"

echo "=== 6. 指标 ==="
m=$(curl -s "http://127.0.0.1:$PORT/metrics")
chk 'serving_ttft_p50_seconds' "$m" "有 ttft 分位（单位秒）"
chk 'serving_itl_p50_seconds' "$m" "有 itl 分位"
chk 'serving_prefix_hit_tokens_total' "$m" "有前缀命中计数器"
chk 'serving_kv_usage_ratio' "$m" "有 KV 占用率"

echo "=== 7. 参数校验 ==="
e=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/v1/stream" \
    -H 'content-type: application/json' -d '{"prompt_ids":[],"max_new":4}')
chk '400' "$e" "空 prompt 返回 400"

echo "=== 8. 优雅退出（SIGTERM） ==="
kill -TERM $SRV
gone=0
for _ in $(seq 1 60); do
    kill -0 $SRV 2>/dev/null || { gone=1; break; }
    sleep 0.1
done
if [ "$gone" = 1 ]; then echo "  ✅ 6 秒内退出"; else echo "  ❌ 没退出"; fail=$((fail+1)); kill -9 $SRV; fi
trap - EXIT

echo
if [ "$fail" = 0 ]; then echo "✅ HTTP 层全部通过"; else echo "❌ $fail 项未过"; fi
exit "$fail"
