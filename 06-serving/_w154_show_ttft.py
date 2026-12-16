"""打印真实负载配对结果的延迟分布：python _w154_show_ttft.py data/real_pair_compileint8.json [qps]

只看 qps 指定的那几轮（默认 32），把 TTFT / 排队 / 端到端 / 输出长度逐轮列出来。
"""
import json
import sys

path = sys.argv[1]
qps = int(sys.argv[2]) if len(sys.argv) > 2 else 32
d = json.load(open(path))
for r in d["runs"]:
    if r["qps"] != qps:
        continue
    tt = r["ttft_ms"]
    ee = r["e2e_ms"]
    print(f"{r['arm']:>6} r={r['round']}  tok/s {r['tok_s']:.1f}  tok {r['tokens']}  wall {r['wall_s']:.2f}s")
    print(f"        TTFT p50 {tt['p50']:.0f} p95 {tt['p95']:.0f} p99 {tt['p99']:.0f} ms"
          f"  queue p50 {r['queue_ms_p50']:.0f} ms")
    print(f"        e2e p50 {ee['p50']:.0f} p95 {ee['p95']:.0f} p99 {ee['p99']:.0f} ms"
          f"  out_len p50 {r['out_len_p50']:.0f}  eos {r.get('finish_eos', '?')}"
          f"  maxnew {r.get('finish_max_new', '?')}")
    print(f"        prefill {r.get('prefill_ms', 0):.0f} ms / {r.get('prefill_calls', 0)} call"
          f"  decode {r.get('decode_ms', 0):.0f} ms / {r.get('decode_calls', 0)} call"
          f"  hit {r.get('prefix_hit_tokens', 0)}  rows_peak {r.get('running_peak', 0)}")
