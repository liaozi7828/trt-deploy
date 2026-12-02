#!/usr/bin/env bash
# _w0_cp.sh -- copy workspace p6 -> ~/projects/p6 (idempotent, whole dir)
#
# 除了拷贝，还要**删掉目标里多余的脚本**：我删掉一个临时调试脚本后，如果只做
# `cp -r`，旧副本会一直躺在 WSL 里 —— 跑 pyright / grep 时会看到"已经不存在的文件"，
# 白白浪费一轮判断。这里只清理 .py/.sh/.md/.json 这几种，别的一概不动。
set -u
WC=$(ls -d /mnt/c/Users/*/Documents/deepseek-harness/default-workspace | head -1)
SRC="$WC/p6"
DST="$HOME/projects/p6"
mkdir -p "$DST"
cp -r "$SRC/." "$DST/"

stale=0
for f in "$DST"/*.py "$DST"/*.sh "$DST"/*.md "$DST"/*.json; do
  [ -e "$f" ] || continue
  if [ ! -e "$SRC/$(basename "$f")" ]; then
    rm -f "$f"
    echo "  removed stale: $(basename "$f")"
    stale=$((stale + 1))
  fi
done

cd "$DST" || exit 1
rm -rf __pycache__
chmod 644 *.py *.sh *.md *.json 2>/dev/null || true
echo "copied: $(ls -1 *.py | wc -l) py, $(ls -1 *.sh | wc -l) sh, stale removed $stale"
