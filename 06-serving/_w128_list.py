#!/usr/bin/env python3
"""列出 pyright 报错细节：python _w128_list.py [文件名前缀...]"""
from __future__ import annotations

import json
import sys

d = json.load(open("/tmp/py6.json", encoding="utf-8"))
want = tuple(sys.argv[1:]) or ("",)
for x in d["generalDiagnostics"]:
    if x["severity"] != "error":
        continue
    f = x["file"].split("/p6/")[-1]
    if not f.startswith(want):
        continue
    line = x["range"]["start"]["line"] + 1
    col = x["range"]["start"]["character"] + 1
    msg = x["message"].splitlines()[0]
    print(f"{f}:{line}:{col}: {msg}  [{x['rule']}]")
