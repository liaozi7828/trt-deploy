#!/usr/bin/env bash
# 确认镜像里的 _selftest_kernel.py 是"带第 10 节且真的跑了"的那一版：
#   1) 先同步（上一次忘了同步，容器里跑的是旧文件，第 10 节只打了个标题）
#   2) 重建镜像（COPY 层变了，pip 层仍命中缓存，约 1 分钟）
#   3) 容器内带 --model 跑满，打印第 10 节那几行
set -uo pipefail
WC=/mnt/c/Users/何俊杰/Documents/deepseek-harness/default-workspace
cd "$HOME/projects/p6"

echo "== 0. 同步 =="
bash "$WC/p6/_w0_cp.sh" 2>&1 | tail -2
echo "-- 源文件的第 10 节门槛 --"
grep -n "if args.model and torch.cuda.is_available" _selftest_kernel.py | head -3
grep -n "^        print(\"\\\\n=== 10" _selftest_kernel.py | head -3

echo
echo "== 1. 重建镜像 =="
CTX="$HOME/docker-ctx-gpu"
rm -rf "$CTX"
mkdir -p "$CTX"
cp -r "$HOME/projects/p6/." "$CTX/"
find "$CTX" -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null
find "$CTX" -maxdepth 1 -type f -exec chmod 644 {} +
find "$CTX" -maxdepth 1 -type f -name "*.sh" -exec chmod 755 {} +
docker build -t p6-serving:gpu \
    --build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ \
    --build-arg TORCH_FIND_LINKS=https://mirrors.aliyun.com/pytorch-wheels/cu128/ \
    -f "$CTX/Dockerfile" "$CTX" 2>&1 | tail -4

echo
echo "== 2. 容器内 10 节自检 =="
HF="$HOME/.cache/huggingface"
QWEN=$(ls -d "$HF"/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/* 2>/dev/null | head -1)
CQ=${QWEN/#$HF//home/app/.cache/huggingface}
echo "容器内模型路径：$CQ"
docker run --rm --device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl \
    -v "$HF":/home/app/.cache/huggingface:ro \
    -e LD_LIBRARY_PATH=/usr/lib/wsl/lib -e HF_HOME=/home/app/.cache/huggingface \
    -e HF_HUB_OFFLINE=1 \
    --entrypoint python p6-serving:gpu _selftest_kernel.py --model "$CQ" \
    > /tmp/k10b.out 2>&1
echo "退出码 $?"
echo "-- 第 10 节 --"
sed -n '/=== 10/,$p' /tmp/k10b.out
echo "-- OK 总数 --"
grep -c '^  OK' /tmp/k10b.out
