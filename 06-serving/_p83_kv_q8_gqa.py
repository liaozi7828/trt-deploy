"""int8 KV 的 GQA 共享 kernel：正确性对拍 + 速度（`_p83_kv_q8_gqa.py`）。

三件事：
1. 对拍：fp16 GQA / int8 GQA / int8 旧逐头 三者在同一份数据上的输出差异；
2. 速度：ctx 384 / 1024 / 4096 / 8192、192 行，量 fp16 GQA、int8 GQA、int8 旧；
3. 换算有效带宽：按"该读多少字节"算 GB/s（int8 是 fp16 的一半）。

跑法（WSL，先 `bash _w0_cp.sh` 同步）：
    ~/.venvs/torch/bin/python _p83_kv_q8_gqa.py
输出：data/kv_q8_gqa.json
"""
from __future__ import annotations

import json
import statistics
import sys
import pathlib

import torch

import paged_attn as pa

torch.manual_seed(0)
dev = "cuda"
OUT = pathlib.Path("data/kv_q8_gqa.json")

ROWS = 192
HQ, HKV, D, BS = 14, 2, 64, 16


def make_case(ctx: int) -> dict:
    """造一份池 + 块表 + seq。行 r 用块 [r*mb, (r+1)*mb)。"""
    mb = (ctx + BS - 1) // BS
    nb = ROWS * mb + 8
    pool_k = torch.randn(nb, BS, HKV, D, device=dev, dtype=torch.float16)
    pool_v = torch.randn(nb, BS, HKV, D, device=dev, dtype=torch.float16)
    block_table = torch.zeros((ROWS, mb + 1), dtype=torch.int32, device=dev)
    for r in range(ROWS):
        block_table[r, :mb] = torch.arange(r * mb, (r + 1) * mb, device=dev,
                                          dtype=torch.int32)
    seq = torch.full((ROWS,), ctx, dtype=torch.int32, device=dev)
    q = torch.randn(ROWS, HQ, 1, D, device=dev, dtype=torch.float16)
    # 每头每通道 absmax → 对称量化
    flat_k = pool_k.float().permute(2, 3, 0, 1).reshape(HKV, D, -1)
    flat_v = pool_v.float().permute(2, 3, 0, 1).reshape(HKV, D, -1)
    sk = (flat_k.abs().amax(-1) / 127.0).clamp_min(1e-6)
    sv = (flat_v.abs().amax(-1) / 127.0).clamp_min(1e-6)
    kq = torch.clamp((pool_k.float() / sk[None, None, :, :]).round(), -127, 127).to(torch.int8)
    vq = torch.clamp((pool_v.float() / sv[None, None, :, :]).round(), -127, 127).to(torch.int8)
    return dict(pool_k=pool_k, pool_v=pool_v, kq=kq, vq=vq, sk=sk, sv=sv,
                block_table=block_table, seq=seq, q=q, ctx=ctx)


def bench(fn, iters: int = 20) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-6))


def run_case(ctx: int) -> dict:
    c = make_case(ctx)
    q, bt, seq = c["q"], c["block_table"], c["seq"]
    scale = 1.0 / (D ** 0.5)
    fp16 = pa.paged_decode(q, c["pool_k"], c["pool_v"], bt, seq, BS, scale)
    i8_gqa = pa.paged_decode(q, c["kq"], c["vq"], bt, seq, BS, scale,
                             k_scale=c["sk"], v_scale=c["sv"], _force_gqa=True)
    i8_old = pa.paged_decode(q, c["kq"], c["vq"], bt, seq, BS, scale,
                             k_scale=c["sk"], v_scale=c["sv"], _force_gqa=False)

    ms_fp16 = bench(lambda: pa.paged_decode(q, c["pool_k"], c["pool_v"], bt, seq, BS, scale))
    ms_i8g = bench(lambda: pa.paged_decode(q, c["kq"], c["vq"], bt, seq, BS, scale,
                                          k_scale=c["sk"], v_scale=c["sv"], _force_gqa=True))
    ms_i8o = bench(lambda: pa.paged_decode(q, c["kq"], c["vq"], bt, seq, BS, scale,
                                          k_scale=c["sk"], v_scale=c["sv"], _force_gqa=False))
    # 逻辑字节：rows × ctx × 2(K,V) × hkv × d × 元素字节
    logical = ROWS * ctx * 2 * HKV * D
    gb_f16 = logical * 2 / ms_fp16 / 1e6
    gb_i8 = logical * 1 / ms_i8g / 1e6
    return dict(ctx=ctx, ms_fp16=round(ms_fp16, 4), ms_i8_gqa=round(ms_i8g, 4),
                ms_i8_old=round(ms_i8o, 4),
                x_i8g_vs_fp16=round(ms_fp16 / ms_i8g, 3),
                x_i8g_vs_old=round(ms_i8o / ms_i8g, 3),
                gbps_fp16=round(gb_f16, 1), gbps_i8_gqa=round(gb_i8, 1),
                rel_i8g_vs_fp16=round(rel(i8_gqa, fp16), 5),
                rel_i8old_vs_fp16=round(rel(i8_old, fp16), 5),
                rel_i8old_vs_i8g=round(rel(i8_old, i8_gqa), 5))


def main() -> int:
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    # 踩时钟：空载 457 MHz 的冷跑没有参考价值
    a = torch.randn(2048, 2048, device=dev, dtype=torch.float16)
    for _ in range(3):
        a @ a
    torch.cuda.synchronize()

    out = []
    for ctx in (384, 1024, 4096, 8192):
        r = run_case(ctx)
        out.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", OUT, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
