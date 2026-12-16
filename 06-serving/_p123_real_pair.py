"""_p123_real_pair.py —— 真实负载上的「同进程交替配对」：

`_p121_real_workload.py` 的阶梯（base → cont → prefix → graph → compile → int8）
是**一台引擎只升不降**，所以每一级的 tok/s 都夹着那一刻的 GPU 时钟。qps=32 那档
尤其明显：同一个 int8 配置在一次运行里 433 tok/s、另一次 718 tok/s。

这里把两个臂各自建一台引擎放在**同一进程**里，按轮交替跑同一批请求、同一组到达
时刻，逐轮配对比值再取中位 —— 时钟漂移被配对抵消，这才是「最终版比原始版快多少」
能拿出去说的数字。

    --pair base-final   base(wave+eager+无前缀)  对 final(continuous+前缀+图+compile+int8)
    --pair compile-int8 compile 对 int8（只差最后一级 int8 W8A8）

用法：
    python _p123_real_pair.py --model "$M" --pair base-final \
        --requests 64 --qps 2,8,32 --rounds 2 --tag basefinal
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

import calib_text  # noqa: E402
from _p121_real_workload import (  # noqa: E402
    OUT_DIR, load_corpus, make_arrivals, make_items, pct, run_load)
from _p23_scale import calibrate, parse_sizes_wide  # noqa: E402
from engine import PagedEngine  # noqa: E402


def make_cfg(args, max_rows: int, num_blocks: int, max_new: int,
             admit: str, prefix: bool) -> dict:
    return dict(
        num_blocks=num_blocks,
        block_size=args.block_size,
        max_running=max_rows,
        max_waiting=1024,
        max_prefill_tokens=args.prefill_tokens,
        max_prefill_batch=args.prefill_batch,
        default_max_new=max_new,
        max_model_len=args.max_model_len,
        admit_mode=admit,
        prefix_cache=prefix,
        eos_token=TOK.eos_token_id,
        request_timeout_s=900.0,
        prefill_chunk=args.prefill_chunk,
    )


TOK: Any = None


def main() -> None:
    global TOK
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pair", choices=["base-final", "compile-int8"],
                    default="base-final")
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--qps", default="2,8,32")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--prefill-tokens", type=int, default=1024)
    ap.add_argument("--prefill-batch", type=int, default=16)
    ap.add_argument("--prefill-chunk", type=int, default=0)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--graph-step-high", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--keep", default="o_proj,down_proj,k_proj,v_proj")
    ap.add_argument("--tag", default="pair")
    args = ap.parse_args()

    TOK = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    docs = load_corpus(TOK, Path(__file__).resolve().parent)
    items = make_items(TOK, docs, args.requests, args.seed, args.max_model_len)
    qps_list = parse_ints(args.qps)
    arrivals = {q: make_arrivals(len(items), q, args.seed) for q in qps_list}

    max_prompt = max(len(it["prompt"]) for it in items)
    max_new = max(it["out"] for it in items)
    max_rows = args.max_rows if hasattr(args, "max_rows") else \
        (-(-len(items) // 16) * 16)
    per_req = -(-(max_prompt + max_new + 16) // args.block_size)
    num_blocks = -(-(per_req * max_rows) // 1024) * 1024
    sizes = parse_sizes_wide(max_rows, args.graph_step_high)
    calib_ids = TOK(calib_text.CALIB_LONG, add_special_tokens=False)["input_ids"]

    cal0 = calibrate()
    print(f"负载：{len(items)} 条 · {len(docs)} 篇 · qps {qps_list} × {args.rounds} 轮"
          f" · 当前算力 {cal0:.1f} TF/s", flush=True)

    # 两个臂的引擎。weak 先建、strong 后建（int8 要标定，依赖 fp16 池的校准路径）。
    t0 = time.perf_counter()
    eng_weak = PagedEngine(args.model, num_blocks=num_blocks,
                           block_size=args.block_size, max_rows=max_rows)
    print(f"  [weak] engine {time.perf_counter() - t0:.1f} s", flush=True)

    t0 = time.perf_counter()
    eng_strong = PagedEngine(args.model, num_blocks=num_blocks,
                             block_size=args.block_size, max_rows=max_rows)
    if args.pair == "compile-int8":
        eng_weak.enable_compile_decode()
        eng_weak.capture(sizes)
        print(f"  [weak] compile+0 图 {time.perf_counter() - t0:.1f} s", flush=True)
    sm = eng_strong.calibrate_int8(calib_ids, alpha=args.alpha)
    n_int8 = eng_strong.enable_int8(
        layers=True, head=False,
        keep=tuple(s for s in args.keep.split(",") if s), smooth=sm)
    eng_strong.enable_compile_decode()
    eng_strong.capture(sizes)
    print(f"  [strong] int8 {n_int8} 个 Linear + compile + "
          f"{len(eng_strong.graph_sizes)} 张图 {time.perf_counter() - t0:.1f} s",
          flush=True)

    cfg = {
        "weak": make_cfg(args, max_rows, num_blocks, max_new,
                         admit="wave" if args.pair == "base-final" else "continuous",
                         prefix=args.pair != "base-final"),
        "strong": make_cfg(args, max_rows, num_blocks, max_new,
                           admit="continuous", prefix=True),
    }
    meta = {
        "config": vars(args),
        "items": {
            "n": len(items),
            "prompt_len_p50": pct([len(it["prompt"]) for it in items], 0.5),
            "prompt_len_max": max_prompt,
        },
        "runs": [],
    }
    out_path = OUT_DIR / f"real_pair_{args.tag}.json"

    def save() -> None:
        out_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                            encoding="utf-8")

    for rnd in range(args.rounds):
        order = ["weak", "strong"] if rnd % 2 == 0 else ["strong", "weak"]
        for q in qps_list:
            for name in order:
                eng = eng_weak if name == "weak" else eng_strong
                cal_b = calibrate()
                r = run_load(eng, items, arrivals[q], args, cfg[name],
                             name, q, rnd)
                cal_a = calibrate()
                r["cal_before"] = cal_b
                r["cal_after"] = cal_a
                r["arm"] = name
                meta["runs"].append(r)
                save()
                print(f"  [{name} qps={q} r={rnd}] {r['tok_s']:.1f} tok/s · "
                      f"TTFT p50 {r['ttft_ms']['p50']:.0f} ms · "
                      f"ITL p50 {r['itl_ms']['p50']:.2f} ms · "
                      f"步 p50 {r['step_ms']['median']:.1f} ms · "
                      f"util {r['gpu_util_pct']:.0f}% · "
                      f"cal {cal_b:.1f}/{cal_a:.1f}", flush=True)

    # ---------------------------------------------------------------- 配对汇总
    print("\n=== 配对汇总（逐轮相除取中位）===")
    for q in qps_list:
        ratios = []
        for rnd in range(args.rounds):
            rs = [r for r in meta["runs"] if r["qps"] == q and r["round"] == rnd]
            weak = next((r["tok_s"] for r in rs if r["arm"] == "weak"), None)
            strong = next((r["tok_s"] for r in rs if r["arm"] == "strong"), None)
            if weak and strong:
                ratios.append(strong / weak)
        med = pct(ratios, 0.5) if ratios else 0.0
        print(f"  qps={q:>2}: strong/weak = {med:.3f}  (每轮 {['%.3f' % x for x in ratios]})")
    print(f"\n写入 {out_path}", flush=True)


def parse_ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


if __name__ == "__main__":
    main()
