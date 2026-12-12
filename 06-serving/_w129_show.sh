#!/usr/bin/env bash
# 打印 pyright 报错行的上下文：bash _w129_show.sh 文件:行 文件:行 ...
set -uo pipefail
cd "/mnt/c/Users/何俊杰/Documents/deepseek-harness/default-workspace/p6" || exit 1
for spec in "$@"; do
  f="${spec%%:*}"
  l="${spec##*:}"
  echo "===== ${f}:${l} ====="
  awk -v c="$l" 'NR>=c-4 && NR<=c+4 {printf "%4d| %s\n", NR, $0}' "$f"
done
