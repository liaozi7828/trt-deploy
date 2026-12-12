"""分页注意力 kernel 的调参扫描：warps / 每次读多少 token / 上下文长度。

`paged_attn.paged_decode` 现在硬编码 `num_warps=1`，每个 program 负责
(一行, 一个 query 头)，沿序列循环。这一步是纯访存：每读 1 字节做约 1 次乘加。
所以要看的是 **GB/s**，不是 TFLOP/s。

扫三件事：
  1. num_warps（1/2/4/8）——一个 program 用几个 warp 并行读 K/V
  2. BS（每次迭代读多少个 KV token：8/16/32/64）
  3. 上下文长度（256/384/1024）——越长得越明显

用法：
    python3 _p28_attn_tune.py --rows 256
"""
from __future__ import annotations

import argparse
import itertools
import time

import torch


def bench(fn, iters: int = 30, warm: int = 10) -> float:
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
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--ctxs", default="256,384,1024")
    ap.add_argument("--warps", default="1,2,4,8")
    ap.add_argument("--blocks", default="8,16,32,64")
    args = ap.parse_args()

    from paged_attn import _paged_decode

    hq, hkv, d = 14, 2, 64
    scale = 1.0 / (d ** 0.5)
    ctxs = [int(x) for x in args.ctxs.split(",")]
    warps_list = [int(x) for x in args.warps.split(",")]
    bs_list = [int(x) for x in args.blocks.split(",")]

    print(f"行数 {args.rows} 头 {hq}/{hkv} 维 {d}（FP16）")
    print(f"{'ctx':>5} {'BS':>4} {'warps':>5} {'ms':>8} {'GB/s':>8} {'相对最好':>8}")
    for ctx in ctxs:
        max_blocks = -(-ctx // min(bs_list))
        pool_blocks = args.rows * max_blocks + 8
        pool_k = torch.randn(pool_blocks, ctx, hkv, d, dtype=torch.float16,
                             device="cuda")
        pool_v = torch.randn(pool_blocks, ctx, hkv, d, dtype=torch.float16,
                             device="cuda")
        q = torch.randn(args.rows, hq, 1, d, dtype=torch.float16, device="cuda")
        out = torch.empty_like(q)
        best = float("inf")
        rows_res = []
        for bs, warps in itertools.product(bs_list, warps_list):
            nb = -(-ctx // bs)
            blocks = [[i * nb + j for j in range(nb)] for i in range(args.rows)]
            bt = torch.tensor(blocks, dtype=torch.int32, device="cuda")
            seq = torch.full((args.rows,), ctx, dtype=torch.int32, device="cuda")

            def call():
                _paged_decode[(args.rows * hq,)](
                    q, pool_k, pool_v, bt, seq, out,
                    q.stride(0), q.stride(1),
                    pool_k.stride(0), pool_k.stride(1), pool_k.stride(2),
                    pool_v.stride(0), pool_v.stride(1), pool_v.stride(2),
                    bt.stride(0), bt.stride(1),
                    out.stride(0), out.stride(1),
                    HQ=hq, HKV=hkv, D=d, BS=bs, SM_SCALE=scale,
                    num_warps=warps,  # pyright: ignore[reportCallIssue]  # triton 启动参数
                )

            try:
                ms = bench(call)
            except Exception as exc:                      # noqa: BLE001
                print(f"{ctx:5d} {bs:4d} {warps:5d}  失败: {type(exc).__name__}: {exc}")
                continue
            nbytes = args.rows * ctx * hkv * d * 2 * 2        # K + V
            gbs = nbytes / (ms * 1e-3) / 1e9
            best = min(best, ms)
            rows_res.append((ms, bs, warps, gbs))
            print(f"{ctx:5d} {bs:4d} {warps:5d} {ms:8.4f} {gbs:8.1f}"
                  f" {'':>8}")
        print(f"  最好 {best:.4f} ms（ctx {ctx}）")
        rows_res.sort()
        top = rows_res[:3]
        print("  前三：" + "，".join(
            f"BS={b}/w={w} {m:.4f} ms {g:.0f} GB/s" for m, b, w, g in top))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
