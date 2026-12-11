"""int8 prefill kernel 对拍（`_p86_prefill_q8_check.py`）。

三条：
1. `paged_prefill(int8 池, k_scale/v_scale)` 与 `gather_sdpa(int8 池, 同一份 scale)`
   的相对误差（应该 < 1e-3：同一份量化数据、只是算法不同）；
2. 与 fp16 池（同一份原始 KV）的相对误差 —— 这才是量化本身的损失（~1%）；
3. 顺带量一下两者的墙钟：dense gather 路径对 32k 上下文就是那个 300 s 超时的元凶。

跑法：~/.venvs/torch/bin/python _p86_prefill_q8_check.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import paged_attn as pa  # noqa: E402

torch.manual_seed(3)
dev = "cuda"
HQ, HKV, D, BS = 14, 2, 64, 16


def build(rows: int, ctx: int, t: int):
    nb_r = -(-(ctx + t) // BS) + 1
    nb = rows * nb_r + 4
    pool_k = torch.randn(nb, BS, HKV, D, device=dev, dtype=torch.float16)
    pool_v = torch.randn(nb, BS, HKV, D, device=dev, dtype=torch.float16)
    kmax = pool_k.float().permute(2, 3, 0, 1).reshape(HKV, D, -1).abs().amax(-1) / 127
    vmax = pool_v.float().permute(2, 3, 0, 1).reshape(HKV, D, -1).abs().amax(-1) / 127
    kq = torch.clamp((pool_k.float() / kmax[None, None]).round(), -127, 127).to(torch.int8)
    vq = torch.clamp((pool_v.float() / vmax[None, None]).round(), -127, 127).to(torch.int8)
    bt = torch.zeros((rows, nb_r + 1), dtype=torch.int32, device=dev)
    for r in range(rows):
        bt[r, :nb_r] = torch.arange(r * nb_r, r * nb_r + nb_r,
                                    device=dev, dtype=torch.int32)
    pos = torch.full((rows,), ctx, dtype=torch.int32, device=dev)
    len_ = torch.full((rows,), ctx + t, dtype=torch.int32, device=dev)
    q = torch.randn(rows, HQ, t, D, device=dev, dtype=torch.float16)
    return dict(pool_k=pool_k, pool_v=pool_v, kq=kq, vq=vq, sk=kmax, sv=vmax,
                bt=bt, pos=pos, len=len_, q=q)


def rel(a, b) -> float:
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-6))


def main() -> int:
    scale = 1.0 / (D ** 0.5)
    for ctx, t, rows in ((256, 64, 3), (4096, 128, 2)):
        c = build(rows, ctx, t)
        args = (c["bt"], c["pos"], c["len"], BS, scale)
        ref16 = pa.paged_prefill(c["q"], c["pool_k"], c["pool_v"], *args)
        t0 = time.perf_counter()
        ref8_dense = pa.gather_sdpa(c["q"], c["kq"], c["vq"], c["bt"],
                                    c["len"], BS, scale,
                                    k_scale=c["sk"], v_scale=c["sv"])
        t_dense = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        got8 = pa.paged_prefill(c["q"], c["kq"], c["vq"], *args,
                                k_scale=c["sk"], v_scale=c["sv"])
        t_kern = (time.perf_counter() - t0) * 1000
        print(f"ctx={ctx} t={t} rows={rows}: "
              f"int8 kernel vs int8 dense rel={rel(got8, ref8_dense):.2e}  "
              f" vs fp16 池 rel={rel(got8, ref16):.2e}  "
              f"墙钟 kernel {t_kern:.1f} ms / dense {t_dense:.1f} ms", flush=True)
    print("ok", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
