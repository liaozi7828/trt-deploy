#!/usr/bin/env bash
# 在真 GPU 镜像里起真引擎（Qwen2.5-0.5B，CUDA Graph），验 HTTP 全链路。
#
# 前置：镜像已构建（bash _w30_docker_gpu.sh）；宿主 HF 缓存里有 Qwen2.5-0.5B-Instruct。
# 用法：bash _w31_gpu_serve.sh
#
# WSL2 关键点：没有 nvidia-container-toolkit 也能用 GPU —— 把 /dev/dxg 和
# /usr/lib/wsl 挂进去即可。前提是镜像里的 torch 与宿主驱动匹配（cu128 对 573.22）。
set -u
IMG=${IMG:-p6-serving:gpu}
NAME=p6-gpu-real
PORT=8124
HF=${HF_CACHE:-$HOME/.cache/huggingface}
ALLOK=1
ok()   { echo "  ✅ $*"; }
bad()  { echo "  ❌ $*"; ALLOK=0; }
chk()  { case "$2" in *"$1"*) ok "$3";; *) bad "$3（实际：$2）";; esac; }

echo "== 0. 清场 =="
docker rm -f "$NAME" >/dev/null 2>&1
echo "  ok"

echo "== 1. 起真引擎容器（--graph，模型从宿主只读挂入） =="
docker run -d --name "$NAME" \
  --device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl \
  -e LD_LIBRARY_PATH=/usr/lib/wsl/lib \
  -v "$HF":/home/app/.cache/huggingface:ro \
  -e HF_HOME=/home/app/.cache/huggingface \
  -p "$PORT":8000 \
  "$IMG" --model Qwen/Qwen2.5-0.5B-Instruct --graph \
  --host 0.0.0.0 --port 8000 --num-blocks 2048 --max-running 16 >/dev/null || { echo "起容器失败"; exit 1; }

echo "== 2. 等引擎就绪（加载权重 + 标定/捕获 + 预热） =="
READY=0
for i in $(seq 1 90); do
  H=$(docker exec "$NAME" python -c "
import urllib.request as u
try: print(u.urlopen('http://127.0.0.1:8000/healthz', timeout=2).read().decode())
except Exception: print('')
" 2>/dev/null | tail -1)
  case "$H" in *'"engine":"PagedEngine"'*) READY=1; echo "  第 ${i} 秒就绪：$H"; break;; esac
  sleep 1
done
[ "$READY" = 1 ] || { bad "90 秒内没就绪"; docker logs --tail 25 "$NAME"; exit 1; }

echo "== 3. 非流式 =="
R=$(docker exec "$NAME" python -c "
import json, urllib.request as u
req = u.Request('http://127.0.0.1:8000/v1/chat/completions',
    data=json.dumps({'messages':[{'role':'user','content':'用一句话说明什么是KV cache'}],'max_tokens':24}).encode(),
    headers={'content-type':'application/json'})
d = json.load(u.urlopen(req, timeout=120))
c = d['choices'][0]['message']['content']
print('CONTENT:', c.replace(chr(10),' ')[:80])
print('TIMINGS:', {k: round(v,2) for k,v in d['timings'].items()})
print('USAGE:', d['usage'])
" 2>&1 | tail -3)
echo "$R" | sed 's/^/  /'
chk "TIMINGS" "$R" "返回了 timings"
case "$R" in
  *"CONTENT: <"*) bad "内容是 token id，chat template 没生效";;
  *"CONTENT: "*)  ok "内容是真文本";;
  *)              bad "没有解析出 content";;
esac

echo "== 4. 流式（SSE） =="
S=$(docker exec "$NAME" python -c "
import json, time, urllib.request as u
req = u.Request('http://127.0.0.1:8000/v1/chat/completions',
    data=json.dumps({'messages':[{'role':'user','content':'从一数到十，用中文数字'}],'max_tokens':32,'stream':True}).encode(),
    headers={'content-type':'application/json','accept':'text/event-stream'})
n = 0; done = False; first = None; text = []; gaps = []; last = None
t0 = time.time()
for raw in u.urlopen(req, timeout=120):
    line = raw.decode().strip()
    if not line.startswith('data:'): continue
    payload = line[5:].strip()
    if payload == '[DONE]': done = True; break
    d = json.loads(payload)
    c = d['choices'][0]['delta'].get('content')
    if c:
        now = (time.time()-t0)*1000
        n += 1
        if first is None: first = now
        elif last is not None: gaps.append(now - last)
        last = now
        text.append(c)
nchars = sum(len(x) for x in text)
print(f'FRAMES: {n}  DONE: {done}  FIRST_MS: {first:.1f}  CHARS: {nchars}')
print('GAPS:', ' '.join(f'{g:.0f}' for g in gaps[:6]) or '(none)')
print('TEXT:', str().join(text)[:60].replace(chr(10),' '))
" 2>&1 | tail -3)
echo "$S" | sed 's/^/  /'
chk "DONE: True" "$S" "收到 [DONE]"
NF=$(echo "$S" | sed -n 's/.*FRAMES: \([0-9]*\).*/\1/p')
if [ "${NF:-0}" -ge 8 ]; then
  ok "逐 token 分帧（$NF 帧 / 32 token）"
elif [ "${NF:-0}" -ge 2 ]; then
  bad "只分出 $NF 帧 —— 帧被合并，客户端看到的是"一次吐一大段"而不是逐字"
else
  bad "帧数 $NF —— 流式没有工作"
fi

echo "== 5. /metrics =="
M=$(docker exec "$NAME" python -c "
import urllib.request as u
t = u.urlopen('http://127.0.0.1:8000/metrics', timeout=10).read().decode()
keep = [l for l in t.splitlines() if any(k in l for k in ('serving_ttft_p50','serving_itl_p50','serving_tokens_persec','serving_steps_total','serving_kv_usage_ratio','serving_prefix_hit'))]
print('\n'.join(keep))
" 2>&1 | head -40)
echo "$M" | sed 's/^/  /'
chk "serving_ttft_p50_seconds" "$M" "有 TTFT 分位"
chk "serving_steps_total" "$M" "有步数计数"

echo "== 6. 容器日志尾部（应看到预热与捕获） =="
docker logs --tail 8 "$NAME" 2>&1 | sed 's/^/  /'

echo "== 7. 清理 =="
docker stop "$NAME" >/dev/null 2>&1 && ok "docker stop 退出码 0" || bad "docker stop 非 0"
docker rm -f "$NAME" >/dev/null 2>&1

echo "== 结论 =="
[ "$ALLOK" = 1 ] && echo "  ✅ 真 GPU 镜像内：Qwen2.5-0.5B + CUDA Graph + 分页 KV 的 HTTP 服务全链路通过" || echo "  ⚠️ 有失败项，见上面的 ❌"
