"""一步 decode 的 6.9 ms 里，staging / 图 / 取 token 各占多少。

`_p15_step_split.py` 把一步拆到"decode 调用 6.86 ms、其中 launch+sync 4.92"，
但没拆出 `_stage_many`（48 行的块表 + seq + token 拷贝）和 `tolist`（取回 48 个
int64）各自的成本。这个脚本直接在真实引擎上隔离测这三块。

用法：
    bash run.sh p6 _p21_stage_cost.py --model ... --rows 48 --iters 30
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def bench(fn, iters: int) -> float:
    for _ in range(3):
        fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=48)
    ap.add_argument("--iters", type=int, default=30)
    args = ap.parse_args()

    import torch
    from engine import PagedEngine

    eng = PagedEngine(args.model, num_blocks=2048, block_size=16,
                      max_rows=args.rows)
    eng.capture((1, 2, 4, 8, 16, 32, args.rows))
    size = eng._graph_for(args.rows)
    assert size is not None, f"{args.rows} 行没有路由到任何图"
    print(f"行数 {args.rows}，路由到的图 {size}")

    # 造一批真实的 staging 输入：48 行，每行 22 个块（337 个 token 需要 22 块）
    blocks = [[i * 4 + j for j in range(22)] for i in range(args.rows)]
    positions = [21 * 16 + 1] * args.rows
    toks = [500 + i for i in range(args.rows)]

    stage = bench(lambda: eng._stage_many(blocks, positions, toks,
                                         args.rows, args.rows), args.iters)

    def graph_only():
        torch.cuda.synchronize()

    sync_idle = bench(graph_only, args.iters)

    def replay():
        eng._graphs[size].replay()
        torch.cuda.synchronize()

    graph = bench(replay, args.iters)

    def replay_nosync():
        eng._graphs[size].replay()

    graph_host = bench(replay_nosync, args.iters)
    torch.cuda.synchronize()

    tokbuf = eng.tokbuf[: args.rows, 0]
    got = bench(lambda: tokbuf.tolist(), 200)

    def full():
        eng.decode([i for i in range(args.rows)], toks, positions, blocks)

    full_ms = bench(full, args.iters)

    print(f"  staging（48 行块表+seq+token）  {stage:6.3f} ms")
    print(f"  空闲 sync（基线）              {sync_idle:6.3f} ms")
    print(f"  图 replay + sync               {graph:6.3f} ms")
    print(f"  图 replay（不等 GPU）           {graph_host:6.3f} ms")
    print(f"  tokbuf.tolist()（48 个 int64）  {got:6.3f} ms")
    print(f"  decode 整体                    {full_ms:6.3f} ms")
    print(f"  ⇒ 扣掉 staging 与 tolist 后的图段 "
          f"{full_ms - stage - got:6.3f} ms")
    print(f"  ⇒ staging 占比 {stage / full_ms * 100:.0f}%、"
          f"tolist 占比 {got / full_ms * 100:.0f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
