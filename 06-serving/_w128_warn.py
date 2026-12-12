#!/usr/bin/env python3
"""列出 pyright 的 warning（reportUnusedExpression 之类）。"""
from __future__ import annotations

import json

d = json.load(open("/tmp/py6.json", encoding="utf-8"))
seen: dict[str, list[str]] = {}
for x in d["generalDiagnostics"]:
    if x["severity"] == "error":
        continue
    f = x["file"].split("/p6/")[-1]
    line = x["range"]["start"]["line"] + 1
    seen.setdefault(f, []).append(f"{line}: {x['message'].splitlines()[0]}")
for f, items in seen.items():
    print(f, "->", "; ".join(items))
