"""长上下文（8k）下 decode 一步的**配对** A/B：fp16 vs int8（`_p96_decode8k_ab.py`）

`_p95_int8_ctx_ab.py` 的四臂是「每臂各建一台引擎、顺序跑」，而那台机的时钟在两次
建引擎之间能飘 8%（标定读到的峰值 30.4–34.1 TFLOP/s），160 → 141 ms 这种差距分不清
是 int8 省的还是时钟送的。这个脚本只做一件事：**两台引擎都建好，交替计时**，
每轮前后各标定一次算力，取逐轮配对比值的中位数。

显存约束：48 行 × 8k 的 fp16 池是 4.7 GiB，放不下两台。所以默认按 24 行建
（fp16 池 2.35 GiB + int8 池 1.18 GiB + 两份权重 1.8 GiB ≈ 5.3 GiB，装得下）。

用法（WSL，先 `bash _w0_cp.sh`）：
    ~/.venvs/torch/bin/python _p96_decode8k_ab.py --model "$M" --pair fp16,int8kv
    ~/.venvs/torch/bin/python _p96_decode8k_ab.py --model "$M" --pair fp16,int8w
输出：data/decode8k_<pair>.json
"""
from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from _p23_scale import calibrate, parse_sizes_wide  # noqa: E402
from engine import PagedEngine  # noqa: E402

# dynamo 默认 recompile_limit=8：多尺寸图 + 精度段会顶到上限，超出后静默退回 eager。
torch._dynamo.config.recompile_limit = 32

OUT_DIR = Path(__file__).resolve().parent / "data"

# arm -> (池 dtype, 计算是否 int8)
ARMS = {
    "fp16": ("fp16", False),
    "fp16b": ("fp16", False),
    "int8w": ("fp16", True),
    "int8kv": ("int8", False),
    "int8w_kv": ("int8", True),
}


def build(model: str, rows: int, ctx: int, num_blocks: int, arm: str,
          calib_ids: list[int], step_high: int) -> PagedEngine:
    pool_dtype, int8_compute = ARMS[arm]
    eng = PagedEngine(model, num_blocks=num_blocks, block_size=16, max_rows=rows,
                      kv_dtype=pool_dtype)
    if pool_dtype == "int8":
        eng.calibrate(calib_ids)
    if int8_compute:
        info = eng.calibrate_int8(calib_ids)
        eng.enable_int8(layers=True, head=True, keep=("o_proj", "down_proj"), smooth=info)
    eng.enable_compile_decode()
    # 关键：capture 之前先把每个要捕的尺寸都空跑一次，触发 inductor/Triton 的编译。
    # 否则 ①第一次 forward 发生在 cudaGraph 捕获期间，JIT 里的 cudaMalloc/cuModuleLoad
    # 会打断捕获；②dynamo 的 recompile_limit 默认 8，尺寸一多就顶到上限、超出的尺寸
    # 静默退回 eager —— 两次 24 行跑出 61 ms / 37.3 ms 对 14.4 ms，就是这么来的。
    sizes = tuple(parse_sizes_wide(rows, step_high))
    _warm(eng, rows, sizes)
    eng.capture(sizes=sizes)
    print(f"  图 {len(eng._graphs)} 张（尺寸 {sizes}）", flush=True)
    return eng


def _warm(eng: PagedEngine, rows: int, sizes: tuple[int, ...]) -> None:
    """捕获前空跑：每个要捕的尺寸都跑一次，把编译与 Triton autotune 触发掉。

    只跑一种尺寸不够：dynamo 的 `recompile_limit` 默认 8，捕 6 个尺寸 + 精度段的
    8 行就会顶到上限，超出的那几个尺寸会**静默退回 eager** —— 于是"int8 慢 2.6 倍"
    其实测的是 eager 对 graph（见 `_p96` 的两次 24 行跑：37.3 ms 对 14.4 ms）。
    """
    for n in sizes:
        blocks = [[i * 2, i * 2 + 1] for i in range(n)]
        eng.decode(list(range(n)), [100] * n, [8] * n, blocks)
    torch.cuda.synchronize()


def time_steps(eng: PagedEngine, rows: int, ctx: int, blocks: list[list[int]],
               iters: int, pos_override: int = -1) -> float:
    toks = [100] * rows
    pos = [ctx if pos_override < 0 else pos_override] * rows
    rids = list(range(rows))
    for _ in range(3):                       # 热身（首步含 staging 的冷页）
        eng.decode(rids, toks, pos, blocks)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        eng.decode(rids, toks, pos, blocks)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pair", default="fp16,int8kv")
    ap.add_argument("--arm", default="",
                    help="单臂模式：只建这一台（fp16/int8w/int8kv/int8w_kv），"
                         "8k × 大 batch 时两台引擎同时在场会顶爆 8 GiB")
    ap.add_argument("--rows", type=int, default=24)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--graph-step-high", type=int, default=16)
    ap.add_argument("--clear-graphs", action="store_true",
                    help="建好引擎后清空 CUDA 图，改走 eager —— 用来区分"
                         "『int8 慢』与『int8 没进图』")
    ap.add_argument("--pos", type=int, default=-1,
                    help="覆盖 decode 的位置（默认 = --ctx）。给一个小值是"
                         "『池子照样 8k、但注意力只看 16 个 token』，用来把注意力"
                         "从一步里摘掉")
    args = ap.parse_args()

    arms = [a.strip() for a in args.pair.split(",") if a.strip()]
    if len(arms) != 2 or arms[0] != "fp16":
        raise SystemExit("--pair 必须是 fp16,<另一个>")

    per_row = -(-(args.ctx + 64) // 16)
    num_blocks = per_row * args.rows + 64
    blocks = [[i * per_row + j for j in range(per_row)] for i in range(args.rows)]
    calib_ids = list(range(1000, 1000 + 2048))

    if args.arm:
        # 单臂模式：8k × 24 行时两台引擎同时在场会顶到 8 GiB（fp16 池 2.33 + int8 池
        # 2.33 + 两份权重），WDDM 会静默换页，于是同一台 int8 引擎在"配对"里量出
        # 38.9 ms、单独跑只要 ~15 ms。这个模式一次只建一台。
        eng = build(args.model, args.rows, args.ctx, num_blocks, args.arm, calib_ids,
                    args.graph_step_high)
        if args.clear_graphs:
            eng._graphs.clear()
        print(f"[{args.arm}] 池 {eng.kv_mib():.1f} MiB 就绪", flush=True)
        ts = []
        for r in range(args.rounds):
            cal = calibrate()
            ms = time_steps(eng, args.rows, args.ctx, blocks, args.iters, args.pos)
            cal2 = calibrate()
            ts.append(ms)
            free, total = torch.cuda.mem_get_info()
            print(f"轮 {r}: [{args.arm}] {ms:7.2f} ms  算力 {cal:.1f}/{cal2:.1f}"
                  f"  显存空闲 {free / 2**30:.2f}/{total / 2**30:.2f} GiB", flush=True)
        out = {"rows": args.rows, "ctx": args.ctx, "arm": args.arm,
               "num_blocks": num_blocks, "median_ms": round(statistics.median(ts), 3),
               "runs": [round(x, 3) for x in ts], "kv_mib": round(eng.kv_mib(), 1)}
        OUT_DIR.mkdir(exist_ok=True)
        path = OUT_DIR / f"decode8k_single_{args.arm}_r{args.rows}.json"
        path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\n中位 {out['median_ms']} ms → {path}", flush=True)
        del eng
        gc.collect()
        torch.cuda.empty_cache()
        return 0

    print(f"rows={args.rows} ctx={args.ctx} blocks={num_blocks} 配对 {arms}", flush=True)
    engs = {}
    for arm in arms:
        engs[arm] = build(args.model, args.rows, args.ctx, num_blocks, arm, calib_ids,
                          args.graph_step_high)
        if args.clear_graphs:
            engs[arm]._graphs.clear()
        print(f"[{arm}] 池 {engs[arm].kv_mib():.1f} MiB 就绪", flush=True)

    ratios, times = [], {a: [] for a in arms}
    for r in range(args.rounds):
        cal = calibrate()
        order = arms if r % 2 == 0 else arms[::-1]   # 交替先后，抵消顺序偏置
        row = {}
        for arm in order:
            row[arm] = time_steps(engs[arm], args.rows, args.ctx, blocks, args.iters,
                                  args.pos)
        cal2 = calibrate()
        ratio = row[arms[1]] / row[arms[0]]
        ratios.append(ratio)
        for a in arms:
            times[a].append(row[a])
        free, total = torch.cuda.mem_get_info()
        print(f"轮 {r}: {arms[0]} {row[arms[0]]:7.2f} ms  {arms[1]} {row[arms[1]]:7.2f} ms"
              f"  比值 {ratio:5.3f}  算力 {cal:.1f}/{cal2:.1f}"
              f"  显存空闲 {free / 2**30:.2f}/{total / 2**30:.2f} GiB", flush=True)

    out = {
        "rows": args.rows, "ctx": args.ctx, "num_blocks": num_blocks, "pair": arms,
        "median_ms": {a: round(statistics.median(times[a]), 3) for a in arms},
        "median_ratio": round(statistics.median(ratios), 4),
        "ratios": [round(x, 4) for x in ratios],
        "kv_mib": {a: round(engs[a].kv_mib(), 1) for a in arms},
    }
    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / f"decode8k_{'_'.join(arms)}.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n中位：{arms[0]} {out['median_ms'][arms[0]]} ms  "
          f"{arms[1]} {out['median_ms'][arms[1]]} ms  比值 {out['median_ratio']}", flush=True)
    print("wrote", path, flush=True)

    for e in engs.values():
        del e
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
