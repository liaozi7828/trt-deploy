"""一步里"行数变大后变贵"的部分到底在 GPU 上还是主机上（`_p26` 的多行版）。

对每个行数分别量三件事，全部同一进程、同一条图缓存、交替 3 轮取中位：
  · staging（主机拼块表 + H2D）
  · 图 replay + sync（GPU 侧）
  · tokbuf.tolist()（D2H + 建 Python 列表）
另加一个只 replay 不同步的版本，用来看"主机能不能跑在 GPU 前面"。

用法：
    $PY _p41_step_parts.py --model "$M" --heights 128,192,256,320,384,448,512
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
    ap.add_argument("--heights", default="128,192,256,320,384,448,512")
    ap.add_argument("--ctx", type=int, default=384)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    heights = [int(x) for x in args.heights.split(",") if x.strip()]
    max_rows = max(heights)
    bs = 16
    per_row = -(-args.ctx // bs)
    num_blocks = -(-(per_row * max_rows) // 1024) * 1024

    from engine import PagedEngine

    eng = PagedEngine(args.model, num_blocks=num_blocks, block_size=bs, max_rows=max_rows)
    eng.capture(tuple(heights))

    blocks = {h: [[i * per_row + j for j in range(per_row)] for i in range(h)] for h in heights}
    seqs = {h: [args.ctx] * h for h in heights}
    toks = {h: [500 + (i % 100) for i in range(h)] for h in heights}

    acc: dict[int, dict[str, list[float]]] = {
        h: {"stage": [], "replay": [], "tolist": [], "host": []} for h in heights}
    for r in range(args.rounds):
        order = heights if r % 2 == 0 else list(reversed(heights))
        for h in order:
            size = eng._graph_for(h)
            assert size == h, (h, size)
            g = eng._graphs[h]
            tb = eng.tokbuf[:h, 0]
            acc[h]["stage"].append(
                bench(lambda h=h: eng._stage_many(blocks[h], seqs[h], toks[h], h, h), args.iters))
            acc[h]["replay"].append(
                bench(lambda g=g: (g.replay(), torch.cuda.synchronize())[0], args.iters))
            acc[h]["tolist"].append(bench(lambda tb=tb: tb.tolist(), 200))
            acc[h]["host"].append(bench(lambda g=g: g.replay(), args.iters))
        print(f"  轮 {r} 完成", flush=True)

    rows_out = []
    print(f"\n{'行数':>5} {'staging':>9} {'replay+sync':>12} {'replay 不等':>12} "
          f"{'tolist':>8} {'合计':>8} {'µs/行':>7}")
    for h in heights:
        m = {k: statistics.median(v) for k, v in acc[h].items()}
        total = m["stage"] + m["replay"] + m["tolist"]
        print(f"{h:5d} {m['stage']:9.3f} {m['replay']:12.3f} {m['host']:12.3f} "
              f"{m['tolist']:8.4f} {total:8.3f} {total * 1000 / h:7.1f}")
        rows_out.append({"rows": h, **{k: round(v, 4) for k, v in m.items()},
                         "total_ms": round(total, 4), "us_per_row": round(total * 1000 / h, 2)})

    out = HERE / "data" / "step_parts.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"ctx": args.ctx, "rows": rows_out},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
