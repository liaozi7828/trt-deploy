#!/usr/bin/env bash
set -u
cd "$HOME/projects/p6" || exit 1
"$HOME/.venvs/torch/bin/python" - <<'PY'
import json
for mode in ("on", "off"):
    d = json.load(open(f"/tmp/pc_{mode}.json"))
    print(mode, "hit_tokens=", d["prefix_hit_tokens"], "steps=", d["steps"],
          "ttft_p50=", round(d["ttft_p50"], 1), "tok_s=", round(d["tok_s"], 1),
          "itl_p50=", round(d["itl_p50"], 2))
PY
