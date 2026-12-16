import json
import sys


def show(path):
    d = json.load(open(path))
    print("=" * 100)
    print(path)
    print("config:", {k: v for k, v in d["config"].items() if k in
                     ("requests", "qps", "rounds", "arms", "max_model_len",
                      "prefill_tokens", "prefill_batch", "graph_step_high",
                      "prefill_chunks", "keep")})
    print("items:", d.get("items"))
    if "acc" in d:
        print("acc:", d["acc"])
    for r in d["runs"]:
        print(
            f"{r['arm']:>8} qps={r['qps']:>2} chunk={r.get('prefill_chunk', '-'):>3} "
            f"r={r['round']} tok/s={r['tok_s']:8.1f} tok={r['tokens']:5d} "
            f"wall={r['wall_s']:6.2f} cal={r['cal_before']:5.1f}/{r['cal_after']:5.1f} "
            f"ttft50={r['ttft_ms']['p50']:7.0f} itl50={r['itl_ms']['p50']:6.2f} "
            f"step50={r['step_ms']['median']:6.2f} util={r['gpu_util_pct']:5.1f} "
            f"pf={r.get('prefill_ms', -1):5.0f}ms/{r.get('prefill_calls', -1):3d}call "
            f"({r['prefill_rows']} row {r['prefill_tokens']} tok) "
            f"dc={r.get('decode_ms', -1):5.0f}ms/{r.get('decode_calls', -1):3d}call "
            f"hit={r['prefix_hit_tokens']} rows={r['running_peak']} "
            f"eos={r['finish_eos']:2d} maxnew={r['finish_max_new']:2d}"
        )


for p in sys.argv[1:]:
    show(p)
