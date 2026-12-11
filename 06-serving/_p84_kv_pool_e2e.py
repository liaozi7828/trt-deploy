"""int8 KV 池的端到端 A/B（`_p84_kv_pool_e2e.py`）。

回答两件事：
1. 把 KV 池换成 int8（GQA 共享 kernel）之后，**服务级**（走 ServingRuntime、
   含批量 prefill）在同一次运行里快了多少 / 慢了多少；
2. 同一份显存能装多少 token（容量账），以及标定的精度代价。

两臂：fp16 池、int8 池。顺序固定 fp16 先跑，int8 第二（int8 要先 calibrate，
建池会重建，放后面省一次重建）。每臂前后都量一次"此刻算力"，给出归一化 tok/s。

用法（WSL，先 bash _w0_cp.sh）：
    ~/.venvs/torch/bin/python _p84_kv_pool_e2e.py --model "$M" --rows 192
输出：data/kv_pool_e2e.json
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from _p22_limit import parse_ints  # noqa: E402
from _p23_scale import calibrate, parse_sizes_wide, run_one  # noqa: E402
from engine import PagedEngine  # noqa: E402
from runtime import RuntimeConfig, ServingRuntime  # noqa: E402
from _p0_profile import GpuSampler  # noqa: E402

OUT = Path(__file__).resolve().parent / "data" / "kv_pool_e2e.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", default="192")
    ap.add_argument("--prompt-len", type=int, default=384)
    ap.add_argument("--output-len", type=int, default=64)
    ap.add_argument("--shared", type=int, default=256)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--num-blocks", type=int, default=8192)
    ap.add_argument("--graph-step-high", type=int, default=32)
    ap.add_argument("--prefill-batch", type=int, default=16)
    ap.add_argument("--prefill-tokens", type=int, default=4096)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--peak", type=float, default=33.7)
    ap.add_argument("--n-body", type=float, default=391e6)
    ap.add_argument("--n-head", type=float, default=136e6)
    ap.add_argument("--no-prefix-cache", action="store_true")
    args = ap.parse_args()

    rows_list = parse_ints(args.rows)
    max_rows = max(rows_list)
    import calib_text  # noqa: E402

    results = []
    for dtype in ("fp16", "int8"):
        eng = PagedEngine(args.model, num_blocks=args.num_blocks,
                          block_size=args.block_size, max_rows=max_rows,
                          kv_dtype=dtype)
        if dtype == "int8":
            tok = eng.tokenizer
            ids = tok(calib_text.CALIB_LONG)["input_ids"][:512]
            info = eng.calibrate(ids)
            print(f"[int8] 标定完成 granularity={eng.quant.granularity} "
                  f"kv_mib={eng.kv_mib():.1f} 返回={info}", flush=True)
        cal_best = calibrate()
        eng.capture(sizes=tuple(parse_sizes_wide(max_rows, args.graph_step_high)))
        for rows in rows_list:
            cal = calibrate()
            r = run_one(eng, args, rows, RuntimeConfig, ServingRuntime, GpuSampler,
                        cal=cal, cal_best=cal_best)
            r["kv_dtype"] = dtype
            r["kv_mib"] = round(eng.kv_mib(), 1)
            results.append(r)
        del eng
        gc.collect()
        torch.cuda.empty_cache()

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n== 汇总 ==", flush=True)
    for r in results:
        print(f"{r['kv_dtype']:>5} rows {r['rows']:>4}: {r['tok_s']:>8.1f} tok/s "
              f"一步 {r['step_ms_median']:>6.2f} ms  TTFT {r['ttft_p50_ms']:>7.1f} ms "
              f"util {r['gpu_util_pct']:>4.1f}%  kv {r['kv_mib']:>7.1f} MiB  "
              f"归一 {r['tok_s_norm']:>8.1f}", flush=True)
    print("wrote", OUT, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
