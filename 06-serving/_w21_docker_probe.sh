#!/usr/bin/env bash
# 探一下这台机器到底能不能跑 GPU 容器，以及缺什么。
# 判据：`docker info` 的 Runtimes 里有没有 nvidia；有才可能 --gpus。
set -u

echo "=== 1. docker 客户端/服务端 ==="
docker version --format '  client {{.Client.Version}} · server {{.Server.Version}}'

echo "=== 2. Runtimes ==="
docker info 2>/dev/null | grep -iE '^ Runtimes|^ Default Runtime' | sed 's/^/  /' || echo "  (读不到)"

echo "=== 3. nvidia-container-toolkit ==="
if command -v nvidia-ctk >/dev/null 2>&1; then
    nvidia-ctk --version 2>&1 | head -2 | sed 's/^/  /'
else
    echo "  未安装 nvidia-ctk"
fi
ls /usr/lib/wsl/lib 2>/dev/null | head -3 | sed 's/^/  wsl-lib: /'
for p in /usr/lib/x86_64-linux-gnu/libnvidia-container.so.1 \
         /usr/lib/wsl/lib/libnvidia-container.so.1; do
    [ -e "$p" ] && echo "  有 $p" || echo "  无 $p"
done

echo "=== 4. 真跑一个 GPU 容器 ==="
if docker run --rm --gpus all hello-world >/dev/null 2>&1; then
    echo "  hello-world 起得来（但这不证明有 GPU）"
fi
docker run --rm --gpus all ubuntu:22.04 nvidia-smi -L 2>&1 | tail -5 | sed 's/^/  /' || true
