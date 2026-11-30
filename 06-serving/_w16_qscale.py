"""_w16_qscale.py —— int8 KV 的粒度诊断：per-layer 还是 per-head？

背景：`_w15_int8.py` 里 int8 KV 的逐位一致率只有 11.5%，输出退化成
"。。。。。。"这种复读。怀疑点是 scale 粒度：per-layer 用一个 absmax 覆盖
24 层 × 2 头，只要某一头有个离群值，整层所有通道的量化步长都会被撑大。

这个脚本不猜，直接算：把 fp16 的 KV 拿来做**往返量化**（quantize → dequantize），
分别用 per-layer / per-head 的 scale，报相对误差。误差大的那一种就是元凶。

注意：这是**离线诊断**，不跑模型推理，也不改任何生产代码。

用法：
    ~/.venvs/torch/bin/python _w16_qscale.py --model "$M"
"""

from __future__ import annotations

import argparse
import statistics

import torch
from transformers import AutoTokenizer

import engine as E

PROMPTS = [
    "请用一句话介绍你自己。",
    "把下面这句话翻译成英文：今天天气很好。",
    "用三句话解释什么是 KV cache。",
    "写一个 Python 函数，返回列表中第二大的元素。",
]


def roundtrip(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """对称往返量化：q = clamp(round(x/s), -127, 127)；x' = q*s。"""
    return torch.clamp((x / scale).round(), -127, 127) * scale


def rel_err(x: torch.Tensor, y: torch.Tensor) -> float:
    return float((x - y).abs().mean() / x.abs().mean().clamp_min(1e-9))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--blocks", type=int, default=64)
    ap.add_argument("--block-size", type=int, default=16)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    eng = E.PagedEngine(args.model, num_blocks=args.blocks,
                        block_size=args.block_size, max_rows=1, kv_dtype="fp16")

    # 把所有 prompt 拼起来一次性 prefill，样本多一点
    ids: list[int] = []
    for p in PROMPTS:
        ids += tok(p, return_tensors=None)["input_ids"]
    L = len(ids)
    need = (L + args.block_size - 1) // args.block_size
    eng.prefill(0, ids, 0, list(range(need)))
    torch.cuda.synchronize()
    print(f"prefill {L} token · {eng.n_kv_heads} 个 KV 头 · head_dim {eng.head_dim}\n")

    print(f"{'层':>3} {'K层max':>9} {'K头max':>9} {'层误差':>8} {'头误差':>8} "
          f"{'V层max':>9} {'V头max':>9} {'层误差':>8} {'头误差':>8}")
    lay_k, head_k, lay_v, head_v = [], [], [], []
    for li in range(eng.num_layers):
        k = eng.pool_k[li][:need].reshape(-1, eng.n_kv_heads, eng.head_dim)[:L].float()
        v = eng.pool_v[li][:need].reshape(-1, eng.n_kv_heads, eng.head_dim)[:L].float()

        s_lk = k.abs().max() / 127.0
        s_lv = v.abs().max() / 127.0
        s_hk = (k.abs().amax(dim=(0, 2)) / 127.0).view(1, -1, 1)
        s_hv = (v.abs().amax(dim=(0, 2)) / 127.0).view(1, -1, 1)

        ek_l = rel_err(k, roundtrip(k, s_lk))
        ek_h = rel_err(k, roundtrip(k, s_hk))
        ev_l = rel_err(v, roundtrip(v, s_lv))
        ev_h = rel_err(v, roundtrip(v, s_hv))
        lay_k.append(ek_l); head_k.append(ek_h)
        lay_v.append(ev_l); head_v.append(ev_h)
        kmax, vmax = float(k.abs().max()), float(v.abs().max())
        print(f"{li:>3} {kmax:>9.2f} {float(k.abs().amax(dim=(0, 2)).max()):>9.2f} "
              f"{ek_l * 100:>7.2f}% {ek_h * 100:>7.2f}% "
              f"{vmax:>9.2f} {float(v.abs().amax(dim=(0, 2)).max()):>9.2f} "
              f"{ev_l * 100:>7.2f}% {ev_h * 100:>7.2f}%")

    print("\n=== 汇总（相对平均绝对误差，越小越好） ===")
    print(f"  K per-layer 中位 {statistics.median(lay_k) * 100:6.2f}% · "
          f"per-head 中位 {statistics.median(head_k) * 100:6.2f}% · "
          f"好 {statistics.median(lay_k) / statistics.median(head_k):.2f}×")
    print(f"  V per-layer 中位 {statistics.median(lay_v) * 100:6.2f}% · "
          f"per-head 中位 {statistics.median(head_v) * 100:6.2f}% · "
          f"好 {statistics.median(lay_v) / statistics.median(head_v):.2f}×")
    worst = max(range(eng.num_layers), key=lambda i: lay_k[i])
    print(f"  K 最差的层 L{worst}：per-layer {lay_k[worst] * 100:.2f}% → "
          f"per-head {head_k[worst] * 100:.2f}%")
    print(f"\n  8 bit 的理论量化误差约 0.11%（1/(127*sqrt(3))*2 ≈ 0.9%）——"
          f" 超过它一个量级就说明 scale 被离群值撑爆了。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
