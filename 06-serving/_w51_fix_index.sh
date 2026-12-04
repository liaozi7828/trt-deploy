#!/usr/bin/env bash
# _w51_fix_index.sh —— 把 p6/README.md 文件索引表里的行数对齐到真实文件。
# 只改「表格行里那个数字」，且只对磁盘上真实存在的文件生效；不存在的行原样不动。
# 输出改了哪些行，方便 diff 复核。
set -euo pipefail
P6="$HOME/projects/p6"
"$HOME/.venvs/torch/bin/python" - "$P6/README.md" <<'EOF'
import re, sys, pathlib
p = pathlib.Path(sys.argv[1])
root = p.parent
pat = re.compile(r"^\| `([^`]+)` \| (\d+) \|(.+)$")
changed, kept = [], 0
out = []
for line in p.read_text(encoding="utf-8").splitlines(keepends=True):
    m = pat.match(line.rstrip("\n"))
    if not m:
        out.append(line); continue
    name, num, rest = m.groups()
    f = root / name
    if not f.is_file():
        out.append(line); continue          # 概念行 / 不存在的路径：不动
    real = len(f.read_text(encoding="utf-8").splitlines())
    if int(num) == real:
        kept += 1
        out.append(line)
    else:
        out.append(f"| `{name}` | {real} |{rest}\n")
        changed.append(f"{name}: {num} -> {real}")
p.write_text("".join(out), encoding="utf-8")
print(f"对齐完成：改 {len(changed)} 行、未变 {kept} 行")
for c in changed:
    print("  ", c)
EOF
