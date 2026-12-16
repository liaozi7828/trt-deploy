"""_w161_chunk_t.py —— 打 §0.18 chunk 扫描的 TTFT/ITL（写 README 用）。"""
import json
from pathlib import Path

D = Path(__file__).resolve().parent / "data"
d = json.loads((D / "real_workload_real_chunk.json").read_text(encoding="utf-8"))
print("top keys", sorted(d.keys()))
print("acc", d.get("acc"))
for r in d["runs"]:
    t = r["ttft_ms"]
    i = r["itl_ms"]
    print(
        f"ck={r['prefill_chunk']:3d} qps={r['qps']:2d} r{r['round']} "
        f"ttft p50={t['p50']:7.0f} p95={t['p95']:7.0f} itl p50={i['p50']:5.2f}"
    )
