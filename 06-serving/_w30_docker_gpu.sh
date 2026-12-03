#!/usr/bin/env bash
# 构建并验证 p6 的 GPU 镜像。
#
# 用法：bash _w30_docker_gpu.sh [--keep]
#   --keep  构建完不删上下文目录（排查用）
#
# 做的事：组构建上下文 → docker build（依赖从 PIP_INDEX_URL 装）→
#         容器内验 torch/CUDA/triton → 纯 Python 自检 → 桩引擎 HTTP 全链路 → 试 GPU 直通。
set -u
CTX=$HOME/docker-ctx-gpu
SRC=$HOME/projects/p6
IMG=p6-serving:gpu
IDX=${PIP_INDEX_URL_HOST:-https://mirrors.aliyun.com/pypi/simple/}
TORCH_FL=${TORCH_FIND_LINKS_HOST:-https://mirrors.aliyun.com/pytorch-wheels/cu128/}
KEEP=0
[ "${1:-}" = "--keep" ] && KEEP=1
ALLOK=1
fail() { echo "❌ $*" >&2; exit 1; }
need() { case "$2" in *"$1"*) echo "  ✅ $3";; *) echo "  ❌ $3（实际输出里没有 '$1'）"; ALLOK=0;; esac; }

echo "== 1. 组构建上下文（ext4 上设权限，/mnt/c 的 chmod 不生效）=="
rm -rf "$CTX"; mkdir -p "$CTX"
cp -r "$SRC/." "$CTX/"
rm -rf "$CTX"/__pycache__ "$CTX"/wheelhouse
find "$CTX" -maxdepth 1 -type f -exec chmod 644 {} +
echo "  文件 $(find "$CTX" -maxdepth 1 -type f | wc -l) · 体积 $(du -sh "$CTX" | cut -f1)"

echo "== 2. docker build（源：$IDX ；torch 轮子：$TORCH_FL）=="
T0=$(date +%s)
docker build -t "$IMG" \
    --build-arg "PIP_INDEX_URL=$IDX" \
    --build-arg "TORCH_FIND_LINKS=$TORCH_FL" \
    "$CTX" 2>&1 | tail -25 || fail "构建失败"
echo "  构建耗时 $(( $(date +%s) - T0 )) 秒"
docker images "$IMG" --format '  镜像 {{.Repository}}:{{.Tag}}  {{.Size}}'

echo "== 3. 容器内验证 =="
echo "-- 3.1 版本与 CUDA 编译期 --"
V=$(docker run --rm --entrypoint python "$IMG" -c "
import importlib.metadata as m, torch
print('torch', torch.__version__)
print('cuda_built', torch.version.cuda)
print('triton', m.version('triton'))
print('cuda_available', torch.cuda.is_available())
print('device_count', torch.cuda.device_count())
" 2>&1) || { echo "$V"; fail "torch 导入失败"; }
echo "$V" | sed 's/^/  /'
need "torch 2.11.0+cu128" "$V" "torch 是 2.11.0+cu128（不是 PyPI 默认那个 cu130 轮子）"
need "cuda_built 12.8" "$V" "编译期 CUDA 12.8（宿主驱动 573.22 只认这个）"
need "triton 3.6" "$V" "triton 3.6（torch 自己带的那个版本）"

echo "-- 3.2 纯 Python 自检（构建期也跑过，这里运行时再确认） --"
S=$(docker run --rm --entrypoint python "$IMG" -c "
import subprocess, sys
for f in ('_selftest.py', '_selftest_runtime.py'):
    r = subprocess.run([sys.executable, f], capture_output=True, text=True)
    tail = (r.stdout or r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr) else ''
    print(f'{f}: exit {r.returncode} | {tail}')
    if r.returncode: sys.exit(1)
" 2>&1) || { echo "$S"; fail "容器内自检失败"; }
echo "$S" | sed 's/^/  /'

echo "-- 3.3 桩引擎全链路（不需要 GPU） --"
docker rm -f p6-gpu-fake >/dev/null 2>&1
docker run -d --name p6-gpu-fake -p 8123:8000 "$IMG" --engine fake --fake-step-ms 3 >/dev/null || fail "起容器失败"
OKH=0
for _ in $(seq 1 60); do
  if docker exec p6-gpu-fake python -c "import urllib.request as u; print(u.urlopen('http://127.0.0.1:8000/healthz',timeout=2).read().decode())" 2>/dev/null > /tmp/hz.out && grep -q '"ok":true' /tmp/hz.out; then OKH=1; break; fi
  sleep 1
done
[ "$OKH" = 1 ] && echo "  ✅ /healthz：$(cat /tmp/hz.out)" || { echo "  ❌ /healthz 超时"; ALLOK=0; }
CHAT=$(docker exec p6-gpu-fake python -c "
import json,urllib.request as u
r=u.Request('http://127.0.0.1:8000/v1/chat/completions',data=json.dumps({'messages':[{'role':'user','content':'你好'}],'max_tokens':6}).encode(),headers={'content-type':'application/json'})
d=json.load(u.urlopen(r,timeout=60)); print(d['choices'][0]['message']['content'][:40], '| timings', sorted(d['timings']))
" 2>&1) || true
echo "  非流式：$CHAT"
case "$CHAT" in *timings*) echo "  ✅ 非流式返回 timings";; *) echo "  ❌ 非流式响应异常"; ALLOK=0;; esac
docker stop p6-gpu-fake >/dev/null 2>&1 && echo "  ✅ docker stop 退出码 0（SIGTERM 优雅退出）" || { echo "  ❌ docker stop 非 0"; ALLOK=0; }
docker rm -f p6-gpu-fake >/dev/null 2>&1

echo "-- 3.4 GPU 直通尝试 --"
GPU_OK=0
if [ -e /dev/dxg ]; then
  echo "  发现 /dev/dxg（WSL2），试 --device /dev/dxg + 挂 /usr/lib/wsl"
  DXG=$(docker run --rm --device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl \
        -e LD_LIBRARY_PATH=/usr/lib/wsl/lib --entrypoint python "$IMG" \
        -c "import torch; print('cuda_available', torch.cuda.is_available(), 'count', torch.cuda.device_count())" 2>&1) || true
  echo "$DXG" | sed 's/^/  /'
  case "$DXG" in *"cuda_available True"*) GPU_OK=1;; esac
fi
if [ "$GPU_OK" = 0 ]; then
  echo "  → 再试一次普通的 --gpus all："
  docker run --rm --gpus all --entrypoint python "$IMG" -c "import torch; print('cuda_available', torch.cuda.is_available())" 2>&1 | tail -3 | sed 's/^/    /'
fi

if [ "$GPU_OK" = 1 ]; then
  echo "-- 3.5 容器内跑 GPU 侧自检（挂宿主 HF 缓存，只读，带 --model 跑满 10 节） --"
  HF=${HF_CACHE:-$HOME/.cache/huggingface}
  # 带 --model 才跑得起来第 7/8/10 节（真模型 token 对比与多尺寸图路由）。
  # 容器内的路径要把宿主的 $HF 前缀换成挂载点，所以直接把宿主的路径拿来做替换。
  QWEN=$(ls -d "$HF"/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/* 2>/dev/null | head -1)
  if [ -z "$QWEN" ]; then
    echo "  ⚠️ 找不到 Qwen 快照，跳过容器内 GPU 自检"
  else
    CQ=${QWEN/#$HF//home/app/.cache/huggingface}
    docker run --rm --device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl \
        -v "$HF":/home/app/.cache/huggingface:ro \
        -e LD_LIBRARY_PATH=/usr/lib/wsl/lib -e HF_HOME=/home/app/.cache/huggingface \
        -e HF_HUB_OFFLINE=1 \
        --entrypoint python "$IMG" _selftest_kernel.py --model "$CQ" \
        > /tmp/k10.out 2>&1
    KRC=$?
    tail -14 /tmp/k10.out | sed 's/^/  /'
    NOK=$(grep -c '^  OK' /tmp/k10.out)
    if [ "$KRC" = 0 ] && grep -q "全部通过" /tmp/k10.out; then
      echo "  ✅ 容器内 GPU 自检通过（$NOK 项 OK）"
    else
      echo "  ❌ 容器内 GPU 自检未通过（退出码 $KRC，$NOK 项 OK）"
      ALLOK=0
    fi
  fi
fi

echo "== 4. 结论 =="
[ "$ALLOK" = 1 ] && echo "  ✅ 镜像构建成功 · torch/triton/CUDA 版本一致 · 纯 Python 自检在容器内通过 · 桩引擎 HTTP 全链路通过"
if [ "$GPU_OK" = 1 ]; then
  echo "  ✅ 容器内可见 GPU，可直接跑 _selftest_kernel.py 与真引擎"
else
  cat <<'EOT'
  ⚠️ 容器内看不到 GPU。本机缺 nvidia-container-toolkit（要 sudo）：
       curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
         | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
       curl -sL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
         | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
         | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
       sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
       sudo nvidia-ctk runtime configure --runtime=docker
       sudo service docker restart     # WSL2 里通常没有 systemd
     装完再跑：bash _w30_docker_gpu.sh
EOT
fi

[ "$KEEP" = 1 ] || rm -rf "$CTX"
echo "完成。"
