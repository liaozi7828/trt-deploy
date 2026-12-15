"""端到端配对：两台引擎**同时驻留**，同一进程里交替跑 `run_one`。

`_p75 --mode e2e` 只能先建一台、跑完再建另一台；int8 臂编译 ~8 分钟，两台之间
隔得太久，测出来的比值在 0.970× 和 1.417× 之间乱跳（同一次 run 里 fp16 一步
10.59 ms，另一次 15.75 ms）。这里把编译放在最前面一次做完，之后两臂交替跑，
每臂前后各量一次当刻算力，用 `tok_s_norm` 做归一化。

用法（先看 GPU 空闲）：
    python _p114_int8_e2e_pair.py --model $M --rounds 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from _p23_scale import OUT_DIR, calibrate, parse_sizes_wide, run_one  # noqa: E402
from _p75_int8_e2e import build  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--rows", type=int, default=192)
    ap.add_argument("--ctx", type=int, default=320)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--keep", default="o_proj,down_proj,k_proj,v_proj")
    ap.add_argument("--head-fp16", action="store_true")
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--shared", type=int, default=192)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--num-blocks", type=int, default=0)
    ap.add_argument("--graph-step-high", type=int, default=32)
    ap.add_argument("--prefill-batch", type=int, default=16)
    ap.add_argument("--prefill-tokens", type=int, default=4096)
    ap.add_argument("--peak", type=float, default=33.7)
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--tag", default="int8_pair")
    args = ap.parse_args()
    args.max_rows = args.rows
    per_req = -(-(args.prompt_len + args.output_len) // args.block_size)
    if args.num_blocks <= 0:
        args.num_blocks = -(-(per_req * args.max_rows) // 1024) * 1024

    from _p2_sched import GpuSampler  # noqa: E402
    from runtime import RuntimeConfig, ServingRuntime  # noqa: E402
    from transformers import AutoConfig  # noqa: E402

    mcfg = AutoConfig.from_pretrained(args.model)
    h, ff, nl = mcfg.hidden_size, mcfg.intermediate_size, mcfg.num_hidden_layers
    args.n_body = nl * (4 * h * h + 3 * h * ff)
    args.n_head = mcfg.vocab_size * h

    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.cache_size_limit = 64

    sizes = parse_sizes_wide(args.max_rows, args.graph_step_high)
    t0 = time.perf_counter()
    eng16 = build(args.model, args, sizes, False)
    print(f"eng16 built in {time.perf_counter() - t0:.1f}s", flush=True)
    t0 = time.perf_counter()
    eng8 = build(args.model, args, sizes, True)
    print(f"eng8 built in {time.perf_counter() - t0:.1f}s", flush=True)

    engines = {"fp16": eng16, "int8": eng8}
    runs: list[dict] = []
    for rnd in range(args.rounds):
        order = ("fp16", "int8") if rnd % 2 == 0 else ("int8", "fp16")
        for arm in order:
            cal_before = calibrate()
            r = run_one(engines[arm], args, args.rows, RuntimeConfig, ServingRuntime,
                        GpuSampler, cal=cal_before, cal_best=cal_before)
            cal_after = calibrate()
            r["arm"] = arm
            r["round"] = rnd
            r["cal_after"] = round(cal_after, 2)
            # 用前后两次算力的几何均值重新归一
            norm_cal = (cal_before + cal_after) / 2.0 or 1.0
            r["tok_s_norm2"] = round(r["tokens"] / r["wall_s"] * (args.peak / norm_cal), 1)
            runs.append(r)
            print(f"round {rnd} arm {arm}: {r['tok_s']:.1f} tok/s  "
                  f"step {r['step_ms_median']} ms  cal {cal_before:.1f}->{cal_after:.1f}  "
                  f"norm {r['tok_s_norm2']:.1f}", flush=True)

    # 每轮配对
    ratios = []
    for rnd in range(args.rounds):
        f = next(x for x in runs if x["round"] == rnd and x["arm"] == "fp16")
        g = next(x for x in runs if x["round"] == rnd and x["arm"] == "int8")
        ratios.append({
            "round": rnd,
            "raw": round(g["tok_s"] / f["tok_s"], 3),
            "norm": round(g["tok_s_norm2"] / f["tok_s_norm2"], 3),
            "fp16_step": f["step_ms_median"],
            "int8_step": g["step_ms_median"],
        })
    print(f"\n配对：{ratios}")
    out = {"runs": runs, "ratios": ratios, "tag": args.tag}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{args.tag}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
