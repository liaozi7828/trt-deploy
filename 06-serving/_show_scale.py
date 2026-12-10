"""把 data/ 下的并发扫描结果打成人看的表（不重跑，只读 JSON）。

用法：
    python3 _show_scale.py data/scale_wide.json data/scale_wide2.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(paths: list[str]) -> int:
    for p in paths:
        path = Path(p)
        d = json.loads(path.read_text(encoding="utf-8"))
        print(f"== {path.name}  prompt {d.get('prompt_len')} / output {d.get('output_len')}"
              f" / shared {d.get('shared_tokens')} / blocks {d.get('num_blocks')}"
              f" / prefill {d.get('prefill_batch', '-')}x{d.get('prefill_tokens_budget', '-')}")
        for r in d["results"]:
            if "tok_s" not in r:
                print(f"  rows {r['rows']:>4}: {r.get('error', '?')}")
                continue
            print(f"  rows {r['rows']:>4}: {r['tok_s']:>8.1f} tok/s  "
                  f"一步 {r['step_ms_median']:>6.2f} ms  util {r['gpu_util_pct']:>4.1f}%  "
                  f"prefill {r.get('prefill_tokens', '-'):>6} tok  "
                  f"整体 {r.get('total_tflop', '-'):>6} TFLOP / {r['wall_s']} s = "
                  f"{r.get('achieved_tflops', '-'):>5} TFLOP/s ({r.get('peak_pct', '-')}%)  "
                  f"TTFT p50 {r.get('ttft_p50_ms', '-'):>6} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
