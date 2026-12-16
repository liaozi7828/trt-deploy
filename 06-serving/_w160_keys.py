"""_w160_keys.py —— 看 §0.18 JSON 的字段名。"""
import json
from pathlib import Path

D = Path(__file__).resolve().parent / "data"
d = json.loads((D / "real_workload_real.json").read_text(encoding="utf-8"))
print(sorted(d["runs"][0].keys()))
for r in d["runs"][:3]:
    print(r)
