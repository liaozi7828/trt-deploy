#!/usr/bin/env bash
# 网络与镜像源可达性（docker build 依赖它）。
set -u
for u in https://pypi.org/simple/fastapi/ \
         https://download.pytorch.org/whl/cu128/ \
         https://registry-1.docker.io/v2/ ; do
    code=$(timeout 25 curl -s -o /dev/null -w '%{http_code} %{time_total}s' "$u" || echo "FAIL")
    printf '  %-45s %s\n' "$u" "$code"
done
echo "=== docker 里能不能上网（镜像构建时 pip 要联网）==="
docker run --rm alpine:3.20 sh -c 'wget -qO- https://pypi.org/simple/ 2>&1 | head -c 40; echo' 2>&1 | tail -2
