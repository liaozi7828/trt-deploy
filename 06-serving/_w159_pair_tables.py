"""_w159_pair_tables.py —— 打 §0.18 配对 JSON 的每轮明细（写 README 用）。"""
import json
from pathlib import Path

D = Path(__file__).resolve().parent / "data"

for name in ("real_pair_basefinal.json", "real_pair_compileint8.json"):
    d = json.loads((D / name).read_text(encoding="utf-8"))
    print("==", name, d.get("pair"), sorted(d.keys()))
    for r in d["runs"]:
        t = r.get("ttft_ms") or {}
        e = r.get("e2e_ms") or {}
        it = r.get("itl_ms") or {}
        print(
            f"{r['arm']:7s} qps={r['qps']:2d} r{r['round']} "
            f"tok={r['tok_s']:7.1f} wall={r.get('wall_s', 0):5.2f} steps={r.get('steps')} "
            f"ttft={t.get('p50', 0):6.0f} itl={it.get('p50', 0):5.2f} e2e={e.get('p50', 0):6.0f} "
            f"util={r.get('util_pct', 0):5.1f} cal={r.get('cal_tflops', 0):5.1f} "
            f"pf={r.get('prefill_ms', 0):6.0f}/{r.get('prefill_calls')}/{r.get('prefill_rows')} "
            f"dc={r.get('decode_ms', 0):6.0f}/{r.get('decode_calls')} "
            f"tokens={r.get('tokens')} eos={r.get('finish_eos')} maxnew={r.get('finish_max_new')}"
        )
