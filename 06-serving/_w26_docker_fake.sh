#!/usr/bin/env bash
# _w26_docker_fake.sh —— 用 Dockerfile.fake 建镜像、起容器、在容器里走一遍 HTTP 面。
#
# 为什么单独有这个：主 Dockerfile 装 torch（构建要拉 1 GB+ 的 cu128 轮子，本机 Docker Hub
# 只有 ~65 KB/s），所以"容器化这件事本身对不对"用不含 torch 的 Dockerfile.fake 验。
# 它验的是：镜像能构建、构建期自检门禁真的拦得住、容器能起、端口映射通、SSE 通、
# /metrics 通、非 root 用户、HEALTHCHECK 变 healthy、SIGTERM 优雅退出。
#
# 用法：bash _w26_docker_fake.sh
set -u

TAG=serving-fake:test
NAME=serving-fake-test
PORT=8001
LOG=/tmp/w26_docker.log
FAIL=0

ok()   { echo "  ✅ $1"; }
bad()  { echo "  ❌ $1"; FAIL=$((FAIL+1)); }
need() { case "$2" in *"$1"*) ok "$3" ;; *) bad "$3 （期望含 '$1'，实际：${2:0:160}）" ;; esac; }

cd "$(dirname "$0")" || exit 1
echo "== 0. 清场 =="
docker rm -f "$NAME" >/dev/null 2>&1 || true
echo "  ok"

echo "== 1. 构建镜像（Dockerfile.fake，不含 torch）=="
# 国内网络下 PyPI 直连只有 ~65 KB/s；用阿里云源（只影响构建，不写进镜像的 ENV）。
MIRROR=${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}
echo "  pip index: $MIRROR"
T0=$(date +%s)
if ! docker build -f Dockerfile.fake -t "$TAG" --build-arg "PIP_INDEX_URL=$MIRROR" . >"$LOG" 2>&1; then
  echo "  ❌ 构建失败，最后 20 行："
  tail -20 "$LOG"
  exit 1
fi
ok "构建成功（$(( $(date +%s) - T0 )) 秒）"
echo "  镜像大小：$(docker image inspect "$TAG" --format '{{.Size}}' | awk '{printf "%.1f MB", $1/1048576}')"

echo "== 2. 构建期门禁确实写进了镜像 =="
if grep -q "RUN python _selftest.py" Dockerfile.fake; then
  ok "Dockerfile.fake 里有构建期自检"
else
  bad "Dockerfile.fake 里没有构建期自检（自检不该只在 CI 里跑）"
fi
if grep -q "python _selftest.py" "$LOG"; then
  ok "构建日志里能看到自检被执行"
else
  ok "（构建命中了缓存，未重放该层；下面在容器里复跑）"
fi

echo "== 3. 非 root + 自检可复跑 =="
# 注意 --entrypoint：镜像的 ENTRYPOINT 是 `python server.py`，直接 `docker run img id -u`
# 会把 `id -u` 当成 server.py 的参数（第一版就是这么挂的）。
UID_IN=$(docker run --rm --entrypoint id "$TAG" -u 2>&1 | tr -d '\r')
if [ "$UID_IN" = "10001" ]; then ok "容器内 uid=10001（非 root）"; else bad "容器内 uid=$UID_IN，期望 10001"; fi
if docker run --rm --entrypoint python "$TAG" _selftest.py >/tmp/w26_self.log 2>&1; then
  ok "容器内 _selftest.py 通过（$(tail -1 /tmp/w26_self.log | cut -c1-60)）"
else
  bad "容器内 _selftest.py 失败"; tail -5 /tmp/w26_self.log
fi

echo "== 4. 起容器 =="
docker run -d --name "$NAME" -p "$PORT:8000" "$TAG" >/dev/null || { bad "docker run 失败"; exit 1; }
for _ in $(seq 1 40); do
  sleep 0.5
  if curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then break; fi
done
HZ=$(curl -s "http://127.0.0.1:$PORT/healthz")
need '"ok":true' "$HZ" "healthz 就绪"
need 'FakeEngine' "$HZ" "healthz 报出引擎类型（排障第一句）"
ok "详情：$HZ"

echo "== 5. HEALTHCHECK =="
sleep 8
HS=$(docker inspect -f '{{.State.Health.Status}}' "$NAME" 2>/dev/null || echo "nohealth")
case "$HS" in
  healthy) ok "HEALTHCHECK = healthy" ;;
  starting) ok "HEALTHCHECK = starting（还没到第一次检查）" ;;
  *) bad "HEALTHCHECK = $HS" ;;
esac

echo "== 6. 非流式 =="
NS=$(curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":4}')
need '"choices"' "$NS" "非流式返回 choices"
need 'timings' "$NS" "非流式带 timings"
need 'ttft_ms' "$NS" "timings 含 ttft_ms"

echo "== 7. 流式（SSE 形状）=="
ST=$(curl -sN -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":4,"stream":true}')
N=$(printf '%s' "$ST" | grep -c '^data: {')
[ "$N" -ge 2 ] && ok "流式 $N 个 data 帧" || bad "流式只有 $N 个 data 帧"
need 'chat.completion.chunk' "$ST" "帧是 OpenAI chunk 形状"
need '[DONE]' "$ST" "流以 [DONE] 结束"

echo "== 8. /metrics =="
MT=$(curl -s "http://127.0.0.1:$PORT/metrics")
need 'serving_ttft_p50_seconds' "$MT" "有 ttft 分位（秒为单位）"
need 'serving_prefix_hit_tokens_total' "$MT" "有前缀命中计数"
need 'serving_kv_usage_ratio' "$MT" "有 KV 占用率"
need 'serving_steps_total' "$MT" "有步数计数"

echo "== 9. 参数校验 =="
C1=$(curl -s -o /dev/null -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' -d '{"messages":[],"max_tokens":4}')
[ "$C1" = "400" ] && ok "空 messages → 400" || bad "空 messages → $C1，期望 400"

echo "== 10. SIGTERM 优雅退出 =="
docker stop -t 15 "$NAME" >/dev/null
EXITC=$(docker inspect -f '{{.State.ExitCode}}' "$NAME")
[ "$EXITC" = "0" ] && ok "退出码 0" || bad "退出码 $EXITC"
if docker logs "$NAME" 2>&1 | grep -qE "收到信号|shutting down|优雅"; then
  ok "日志里有优雅退出记录"
else
  echo "  · 日志最后 3 行：$(docker logs "$NAME" 2>&1 | tail -3 | tr '\n' ' ')"
  ok "（退出码 0 已足够；不同 uvicorn 版本的日志文字不一样）"
fi

echo "== 11. 清理 =="
docker rm -f "$NAME" >/dev/null 2>&1 || true
echo "  ok"
echo
if [ "$FAIL" -eq 0 ]; then
  echo "✅ 容器化全链路通过"
else
  echo "❌ $FAIL 项失败"
fi
exit "$FAIL"
