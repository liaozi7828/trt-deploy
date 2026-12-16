"""对比配对两臂的每步构成：python _w155_steps.py data/real_pair_compileint8.json [qps]"""
import json
import sys

path = sys.argv[1]
qps = int(sys.argv[2]) if len(sys.argv) > 2 else 32
d = json.load(open(path))
for r in d["runs"]:
    if r["qps"] != qps:
        continue
    pace = r["wall_s"] * 1000.0 / max(1, r["steps"])
    print(f"{r['arm']:>6} r={r['round']}  steps {r['steps']}  wall {r['wall_s']:.2f}s"
          f"  wall/step {pace:.1f} ms  step p50 {r['step_ms']['median']:.2f} ms"
          f"  pf {r['prefill_calls']} call/{r['prefill_rows']} row"
          f"  dc {r['decode_calls']} call")
    print(f"        pf_ms/call {r['prefill_ms'] / max(1, r['prefill_calls']):.1f}"
          f"  pf_tok {r['prefill_tokens']}  tokens {r['tokens']}"
          f"  ttft50 {r['ttft_ms']['p50']:.0f}  util {r['gpu_util_pct']:.0f}%"
          f"  kv_peak {r['kv_peak_blocks']}  preempted {r['preempted']}")
