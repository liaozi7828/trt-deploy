"""同一进程里把"一步 decode"按成分拆开，看每行的成本随行数怎么变。

`_p26_step_breakdown.py` 只量一个行数；这台机器降频，跨运行不可比，所以这里
一个进程、一套引擎、一次 capture 覆盖所有行数，交替两轮取中位，报**每行成本**：

    staging         主机侧写块表/位置/token
    replay+sync     图 replay 并等它跑完
    注意力          单独跑 paged_decode（24 层合计）
    GEMM 与其余     replay - 注意力（含 LM head、RMSNorm、KV 写入、argmax）

如果 512 行时"每行更贵"，这张表会指出贵在哪个成分。

用法：
    $PY _p45_breakdown_rows.py --model "$M" --heights 192,256,384,512
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def bench(fn, iters: int, warm: int = 3) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--heights", default="192,256,384,512")
    ap.add_argument("--ctx", type=int, default=384)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=2)
    args = ap.parse_args()

    heights = [int(x) for x in args.heights.split(",") if x.strip()]
    max_rows = max(heights)
    bs = 16
    per_row = -(-args.ctx // bs)
    num_blocks = -(-(per_row * max_rows) // 1024) * 1024

    from engine import PagedEngine
    from paged_attn import paged_decode

    eng = PagedEngine(args.model, num_blocks=num_blocks, block_size=bs, max_rows=max_rows)
    eng.capture(tuple(heights))
    missing = [h for h in heights if h not in eng._graphs]
    if missing:
        raise RuntimeError(f"没捕到图：{missing}")

    n_kv, hd, n_h = eng.n_kv_heads, eng.head_dim, eng.n_heads
    scale = float(hd) ** -0.5
    blocks = {h: [[i * per_row + j for j in range(per_row)] for i in range(h)] for h in heights}
    positions = {h: [args.ctx - 1] * h for h in heights}
    toks = {h: [500 + (i % 100) for i in range(h)] for h in heights}

    # 单独量注意力用的池子（形状与引擎一致，内容无关）
    pool_k = torch.randn(eng.num_blocks + 1, bs, n_kv, hd, dtype=torch.float16, device="cuda")
    pool_v = torch.randn(eng.num_blocks + 1, bs, n_kv, hd, dtype=torch.float16, device="cuda")

    rows_out = []
    for rnd in range(args.rounds):
        order = heights if rnd % 2 == 0 else list(reversed(heights))
        for h in order:
            gsize = eng._graph_for(h)
            assert gsize is not None, f"{h} 行没有路由到任何图"
            g = eng._graphs[gsize]
            stage = bench(lambda h=h: eng._stage_many(blocks[h], positions[h], toks[h], h, h),
                          args.iters)
            rep_sync = bench(lambda g=g: (g.replay(), torch.cuda.synchronize())[0], args.iters)
            rep = bench(lambda g=g: g.replay(), args.iters)
            q = torch.randn(h, n_h, hd, dtype=torch.float16, device="cuda")
            bt = torch.tensor(blocks[h], dtype=torch.int32, device="cuda")
            seq = torch.full((h,), args.ctx, dtype=torch.int32, device="cuda")
            attn = bench(lambda: paged_decode(q, pool_k, pool_v, bt, seq, bs, scale), args.iters)
            del q, bt, seq
            full = bench(lambda h=h: eng.decode(list(range(h)), toks[h], positions[h], blocks[h]),
                         args.iters)
            rows_out.append({"round": rnd, "rows": h, "stage_ms": stage,
                             "replay_sync_ms": rep_sync, "replay_ms": rep,
                             "attn_ms": attn, "attn24_ms": attn * 24,
                             "gemm_ms": rep_sync - attn * 24, "full_ms": full})
            print(f"  轮 {rnd} 行 {h:4d}: 整体 {full:7.3f}  阶段 {stage:5.3f} "
                  f"replay+sync {rep_sync:7.3f}  注意力×24 {attn * 24:6.3f}  "
                  f"GEMM+其余 {rep_sync - attn * 24:7.3f}", flush=True)

    print(f"\n{'行数':>5} {'整体 ms':>8} {'每行 µs':>9} {'staging':>8} {'replay':>8} "
          f"{'注意力×24':>10} {'GEMM+其余':>10} | {'每行 µs':>8} {'每行 µs':>8} {'每行 µs':>8}")
    print(f"{'':>5} {'':>8} {'':>9} {'ms':>8} {'+sync ms':>8} {'ms':>10} {'ms':>10} "
          f"| {'staging':>8} {'注意力':>8} {'GEMM':>8}")
    summary = []
    for h in heights:
        got = [r for r in rows_out if r["rows"] == h]
        med = lambda k: statistics.median([r[k] for r in got])  # noqa: E731
        full, stage = med("full_ms"), med("stage_ms")
        rep_sync, attn, gemm = med("replay_sync_ms"), med("attn24_ms"), med("gemm_ms")
        print(f"{h:5d} {full:8.3f} {full * 1000 / h:9.1f} {stage:8.3f} {rep_sync:8.3f} "
              f"{attn:10.3f} {gemm:10.3f} | {stage * 1000 / h:8.1f} {attn * 1000 / h:8.1f} "
              f"{gemm * 1000 / h:8.1f}")
        summary.append({"rows": h, "full_ms": full, "us_per_row": full * 1000 / h,
                        "stage_ms": stage, "replay_sync_ms": rep_sync,
                        "attn24_ms": attn, "gemm_ms": gemm,
                        "us_per_row_attn": attn * 1000 / h,
                        "us_per_row_gemm": gemm * 1000 / h})

    out = HERE / "data" / "breakdown_rows.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"ctx": args.ctx, "rows": rows_out, "summary": summary},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
