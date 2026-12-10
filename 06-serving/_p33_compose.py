"""在**同一次运行、同一个时钟**下把一步的成本合成出来，别跨运行拼账。

`_p26/_p29/_p30` 各自量过一段（staging、注意力、GEMM），但它们是不同运行、
不同时钟，拼起来和实测的一步对不上（差 9 ms 左右）。这一支做四件事：

  1. 全量：staging + replay + sync
  2. 只 replay：staging 只做一次，之后只 replay
  3. 只 staging：不 replay
  4. 注意力换成空操作后再捕获一张，量"无注意力"
  5. 裸 cuBLAS 量 lm_head（同进程同时钟）

于是 `replay = 全量 - staging`，`注意力 = replay - replay_noattn`，
`head` 直接量，剩下的 `replay - 注意力 - head` 就是 24 层的 GEMM 与小算子。

用法：
    python3 _p33_compose.py --model "$M" --rows 256
"""
from __future__ import annotations

import argparse
import time

import torch


def bench(fn, iters: int = 15, warm: int = 5) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def build(model: str, rows: int, bs: int, ctx: int, *, no_attn: bool = False):
    import engine as engine_mod

    if no_attn:
        orig = engine_mod.paged_decode

        def fake(q, pool_k, pool_v, block_table, seq, block_size, scale,
                 k_scale=None, v_scale=None):
            return torch.zeros_like(q)

        engine_mod.paged_decode = fake
    eng = engine_mod.PagedEngine(model, num_blocks=(-(-ctx // bs)) * rows + 64,
                                 block_size=bs, max_rows=rows)
    eng.enable_compile_decode()
    eng.capture((rows,))
    if no_attn:
        engine_mod.paged_decode = orig
    return eng


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=384)
    args = ap.parse_args()

    bs, rows, ctx = args.block_size, args.rows, args.ctx
    per_row = -(-ctx // bs)
    blocks = [[i * per_row + j for j in range(per_row)] for i in range(rows)]
    positions = [ctx - 1] * rows
    toks = [500] * rows

    eng = build(args.model, rows, bs, ctx)
    g = eng._graphs[rows]

    def stage():
        eng._stage_many(blocks, positions, toks, rows, rows)

    def full():
        stage()
        g.replay()
        torch.cuda.synchronize()

    stage()                     # 先把 staging 落在外面
    def replay_only():
        g.replay()
        torch.cuda.synchronize()

    def stage_only():
        stage()
        torch.cuda.synchronize()

    t_full = bench(full)
    t_replay = bench(replay_only)
    t_stage = bench(stage_only)
    del eng
    torch.cuda.empty_cache()

    eng2 = build(args.model, rows, bs, ctx, no_attn=True)
    g2 = eng2._graphs[rows]
    def full2():
        eng2._stage_many(blocks, positions, toks, rows, rows)
        g2.replay()
        torch.cuda.synchronize()
    t_noattn = bench(full2)
    del eng2
    torch.cuda.empty_cache()

    # head：同进程、同一时钟下量裸 cuBLAS
    x = torch.randn(rows, 896, dtype=torch.float16, device="cuda")
    w = torch.randn(896, 151936, dtype=torch.float16, device="cuda")
    t_head = bench(lambda: torch.matmul(x, w), iters=30)

    attn = t_full - t_noattn
    print(f"  行数 {rows}，ctx {ctx}，全量 {t_full:.3f} ms")
    print(f"    staging        {t_stage:7.3f} ms  ({t_stage / t_full * 100:4.1f}%)")
    print(f"    replay         {t_replay:7.3f} ms  ({t_replay / t_full * 100:4.1f}%)")
    print(f"    其中 注意力    {attn:7.3f} ms  ({attn / t_full * 100:4.1f}%)")
    print(f"    其中 lm_head   {t_head:7.3f} ms  ({t_head / t_full * 100:4.1f}%)")
    rest = t_replay - attn - t_head
    print(f"    其余（24 层 GEMM + 点算子 + 图开销） {rest:7.3f} ms"
          f"（{rest / t_full * 100:4.1f}%，每层 {rest / 24:.3f} ms）")
    print(f"  合计核对：staging {t_stage:.3f} + replay {t_replay:.3f} = "
          f"{t_stage + t_replay:.3f}（全量 {t_full:.3f}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
