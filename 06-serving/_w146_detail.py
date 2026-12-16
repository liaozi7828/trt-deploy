import json
d = json.load(open("data/real_workload_real.json"))
keys = ["arm","qps","wall_s","tokens","tok_s","steps","running_peak","prefill_rows",
        "prefill_tokens","decode_rows","prefix_hit_tokens","queue_ms_p50","step_ms",
        "itl_ms","ttft_ms","e2e_ms","gpu_util_pct","preempted","kv_peak_blocks"]
for r in d["runs"]:
    if r["qps"] != 32:
        continue
    print({k: r.get(k) for k in keys})
