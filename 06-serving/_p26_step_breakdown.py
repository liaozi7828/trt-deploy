"""一步 decode 的 21.6 ms 里，GEMM 占多少、注意力占多少、主机侧占多少。

`_p25_shape.py` 量出：M=256 时这些形状自己能做到约 27.7 TFLOP/s（MLP 32.2、
Attn 方阵 17.3、LM head 28.3），按这个折算一步该是 9.7 ms；而 `_p23_scale.py`
实测 21.6 ms。差的那 12 ms 要么在非 GEMM 的算子里（分页注意力、RMSNorm、
KV 写入、argmax），要么在主机侧（staging / tolist / replay 开销）。

这个脚本把两层拆开量：

  1. 主机侧：staging、replay、`tokbuf.tolist()`、`decode()` 整体
  2. 设备侧：单独跑 `paged_decode`（同样的行数、同样的上下文长度），
     和图 replay 相减就得到"GEMM + 其余"的部分

用法：
    python3 _p26_step_breakdown.py --rows 256 --ctx 384
"""
from __future__ import annotations

import argparse
import time

import torch


def bench(fn, iters: int = 20, warm: int = 5) -> float:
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
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=384, help="每条请求已算的 token 数")
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()

    from engine import PagedEngine

    bs = 16
    per_row = -(-args.ctx // bs)
    eng = PagedEngine(args.model, num_blocks=max(2048, per_row * args.rows * 2),
                      block_size=bs, max_rows=args.rows)
    eng.capture((args.rows,))
    size = eng._graph_for(args.rows)
    assert size is not None and size == args.rows, (size, args.rows)

    blocks = [[i * per_row + j for j in range(per_row)] for i in range(args.rows)]
    positions = [(args.ctx - 1)] * args.rows
    toks = [500 + (i % 100) for i in range(args.rows)]

    stage = bench(lambda: eng._stage_many(blocks, positions, toks, args.rows, args.rows),
                  args.iters)
    graph = bench(lambda: (eng._graphs[size].replay(), torch.cuda.synchronize())[0],
                  args.iters)
    graph_host = bench(lambda: eng._graphs[size].replay(), args.iters)
    tokbuf = eng.tokbuf[: args.rows, 0]
    got = bench(lambda: tokbuf.tolist(), 200)

    def full():
        eng.decode(list(range(args.rows)), toks, positions, blocks)

    full_ms = bench(full, args.iters)

    # 单独量分页注意力：14 个 query 头、2 个 KV 头、头维 64、每条 384 上下文
    from paged_attn import paged_decode
    n_kv, hd, n_h = 2, 64, 14
    pool_k = torch.randn(eng.num_blocks, bs, n_kv, hd, dtype=torch.float16, device="cuda")
    pool_v = torch.randn(eng.num_blocks, bs, n_kv, hd, dtype=torch.float16, device="cuda")
    q = torch.randn(args.rows, n_h, hd, dtype=torch.float16, device="cuda")
    bt = torch.tensor(blocks, dtype=torch.int32, device="cuda")
    seq = torch.full((args.rows,), args.ctx, dtype=torch.int32, device="cuda")
    scale = 1.0 / (hd ** 0.5)
    attn = bench(lambda: paged_decode(q, pool_k, pool_v, bt, seq, bs, scale),
                 args.iters)

    print(f"行数 {args.rows}、上下文 {args.ctx}、图 {size}")
    print(f"  decode 整体                {full_ms:7.3f} ms")
    print(f"  ├ staging                  {stage:7.3f} ms")
    print(f"  ├ tolist(取 256 个 token)   {got:7.3f} ms")
    print(f"  ├ 图 replay + sync         {graph:7.3f} ms")
    print(f"  ├ 图 replay（不等 GPU）     {graph_host:7.3f} ms")
    print(f"  └ 剩余（调度器等）          {full_ms - stage - got - graph:7.3f} ms")
    print(f"  单独量分页注意力（24 层合计要 ×24）  {attn:7.3f} ms/层？"
          f"  ← 这个 kernel 一次算全部 query 头，即整个第 l 层的注意力")
    print(f"  ⇒ 24 层注意力合计          {attn * 24:7.3f} ms"
          f"（占图 {attn * 24 / graph * 100:.0f}%）")
    print(f"  ⇒ GEMM 与其余             {graph - attn * 24:7.3f} ms"
          f"（{100 - attn * 24 / graph * 100:.0f}%）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
