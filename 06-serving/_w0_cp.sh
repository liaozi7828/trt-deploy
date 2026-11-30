#!/usr/bin/env bash
# _w0_cp.sh -- copy workspace p6 -> ~/projects/p6 (idempotent, whole dir)
set -u
WC=$(ls -d /mnt/c/Users/*/Documents/deepseek-harness/default-workspace | head -1)
mkdir -p "$HOME/projects/p6"
cp -r "$WC/p6/." "$HOME/projects/p6/"
cd "$HOME/projects/p6" || exit 1
rm -rf __pycache__
chmod 644 *.py *.sh *.md 2>/dev/null || true
echo "copied: $(ls -1 *.py | wc -l) py, $(ls -1 *.sh | wc -l) sh"
grep -c "commit_prefix_incremental" sched.py
