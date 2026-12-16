import json

d = json.load(open("data/real_workload_real_ci.json"))
for r in d["runs"]:
    print("=" * 70)
    for k, v in r.items():
        s = json.dumps(v, ensure_ascii=False)
        if len(s) > 140:
            s = s[:140] + "..."
        print(" ", k, s)
