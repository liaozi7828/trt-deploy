#!/usr/bin/env python3
"""把 pyright --outputjson 的结果按 (文件, 规则) 汇总，方便决定先修哪一类。"""
from __future__ import annotations

import collections
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "/tmp/py6.json"
d = json.load(open(path, encoding="utf-8"))

err = collections.Counter()
warn = collections.Counter()
files = collections.Counter()
for x in d["generalDiagnostics"]:
    f = x["file"].split("/p6/")[-1]
    rule = x["rule"] or "-"
    n = len(x.get("range", {}).get("start", {})) or 1
    del n
    if x["severity"] == "error":
        err[(f, rule)] += 1
        files[f] += 1
    else:
        warn[(f, rule)] += 1

print(f"===== errors {sum(err.values())} in {len(files)} files, warnings {sum(warn.values())} =====")
for (f, r), n in sorted(err.items(), key=lambda kv: (-kv[1], kv[0])):
    print(f"{n:3d}  {f:34s} {r}")
print()
for (f, r), n in sorted(warn.items(), key=lambda kv: (-kv[1], kv[0])):
    print(f"w{n:3d} {f:34s} {r}")
