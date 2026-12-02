import json
import sys

for mode in ("on", "off"):
    try:
        d = json.load(open(f"/tmp/pc_{mode}.json"))
    except Exception as exc:                       # noqa: BLE001
        print(mode, "读不出:", exc)
        continue
    rows = d if isinstance(d, list) else (d.get("rows") or d.get("requests") or [])
    print(f"--- {mode} --- type={type(d).__name__} n={len(rows)}")
    if not rows:
        print("  keys:", list(d.keys())[:20] if isinstance(d, dict) else "-")
        continue
    print("  keys:", sorted(rows[0].keys()))
    for i, r in enumerate(rows):
        t = r.get("ttft_ms", r.get("ttft", -1))
        hit = r.get("prefix_hit", r.get("cached_tokens", "-"))
        print(f"  #{i} ttft={t} hit={hit}")
