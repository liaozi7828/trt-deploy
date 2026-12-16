import json

d = json.load(open("data/real_workload_real.json"))
runs = d["runs"]
print("meta:", json.dumps(d.get("meta", {}), ensure_ascii=False)[:400])
print("acc:", d.get("acc"))
cals = [r["cal_before"] for r in runs] + [r["cal_after"] for r in runs]
cb = max(cals)
print(f"cal max {cb:.1f}, min {min(cals):.1f}")
print(f"{'arm':8s} {'qps':>4s} {'tok_s':>8s} {'cal_b':>6s} {'cal_a':>6s} {'norm':>8s} "
      f"{'req/s':>7s} {'TTFTp50':>8s} {'TTFTp95':>8s} {'ITLp50':>7s} {'ITLp95':>7s} "
      f"{'outp50':>6s} {'pf_rows':>7s} {'pf_tok':>7s} {'hit':>7s} {'eos':>4s} {'maxnew':>6s} {'util':>5s}")
for r in runs:
    norm = r["tok_s"] * cb / max(1e-9, r["cal_before"])
    print(f"{r['arm']:8s} {r['qps']:4d} {r['tok_s']:8.1f} {r['cal_before']:6.1f} {r['cal_after']:6.1f} {norm:8.1f} "
          f"{r['req_s']:7.2f} {r['ttft_ms']['p50']:8.1f} {r['ttft_ms']['p95']:8.1f} {r['itl_ms']['p50']:7.1f} {r['itl_ms']['p95']:7.1f} "
          f"{r['out_len_p50']:6.1f} {r['prefill_rows']:7d} {r['prefill_tokens']:7d} {r['prefix_hit_tokens']:7d} "
          f"{r['finish_eos']:4d} {r['finish_max_new']:6d} {r['gpu_util_pct']:5.1f}")
print()
for qps in sorted({r["qps"] for r in runs}):
    rs = [r for r in runs if r["qps"] == qps]
    base = [r for r in rs if r["arm"] == "base"][0]
    print(f"qps={qps}: " + "  ".join(
        f"{r['arm']}={r['tok_s']/base['tok_s']:.2f}x(norm {r['tok_s']*cb/r['cal_before']/(base['tok_s']*cb/base['cal_before']):.2f}x)"
        for r in rs))
