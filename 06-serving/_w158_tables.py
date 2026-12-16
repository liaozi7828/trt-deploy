"""_w158_tables.py —— 把 §0.18 要写成表格的四个 JSON 打成 markdown 行。"""
import json
from pathlib import Path

D = Path(__file__).resolve().parent / "data"


def load(name):
    return json.loads((D / name).read_text(encoding="utf-8"))


d = load("real_workload_real.json")
print("== real_workload_real extras")
for r in d["runs"]:
    print(f"{r['arm']:8s} qps={r['qps']:2d} pf_rows={r.get('prefill_rows')} pf_tokens={r.get('prefill_tokens')} "
          f"hit={r.get('prefix_hit_tokens')} steps={r.get('steps')} dc_rows={r.get('decode_rows')} "
          f"eos={r.get('finish_eos')} maxnew={r.get('finish_max_new')} preempt={r.get('preempted')} "
          f"kv_peak={r.get('kv_peak_blocks')} queue={r.get('queue_ms_p50')}")

d = load("real_workload_real_chunk.json")
print("== real_chunk extras")
for r in d["runs"]:
    print(f"ck={r.get('prefill_chunk'):3d} qps={r['qps']:2d} r{r['round']} tok_s={r['tok_s']:.1f} "
          f"pf_rows={r.get('prefill_rows')} pf_tokens={r.get('prefill_tokens')} hit={r.get('prefix_hit_tokens')} "
          f"steps={r.get('steps')} pf_calls={r.get('prefill_calls')} pf_ms={r.get('prefill_ms')} "
          f"e2e={r['e2e_ms']['p50']:.0f} eos={r.get('finish_eos')} maxnew={r.get('finish_max_new')}")
