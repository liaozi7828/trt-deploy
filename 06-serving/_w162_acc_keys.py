"""_w162_acc_keys.py —— 看 §0.18 各 JSON 的顶层键和 acc 字段。"""
import json
from pathlib import Path

D = Path(__file__).resolve().parent / "data"
for name in sorted(p.name for p in D.glob("real_*.json")):
    d = json.loads((D / name).read_text(encoding="utf-8"))
    print(name, sorted(d.keys()), "acc=", d.get("acc"))
