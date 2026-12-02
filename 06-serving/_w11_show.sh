#!/usr/bin/env bash
set -u
cd "$HOME/projects/p6" || exit 1
"$HOME/.venvs/torch/bin/python" - <<'PY'
import json
for mode in ("on", "off"):
    d = json.load(open(f"/tmp/pc_{mode}.json"))
    print("=====", mode, type(d).__name__)
    print(json.dumps(d, ensure_ascii=False)[:900])
    print()
PY
