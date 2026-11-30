#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""_w20_gran.py —— 粒度 vs 迁移：per-layer / per-channel 到底谁更好？

## 为什么必须单独做这个实验

`_w18_iso.py` 第一版给出过"V 做 per-channel 反而更差（7.12% vs 1.74%）"。
这个结论**不可能对**：粒度更细、且 scale 来自同一批数据时，量化误差只能更小
（每个通道的 absmax ≤ 整层的 absmax，步长只会变小）。复查后发现是**比较不
公平**，两个变量被混在一起：

    per-layer  用的是 `absmax_scale(v)`      ← 在**待测数据**上现算（oracle）
    per-channel 用的是 `e8._scales(li)`      ← 在**标定 prompt** 上算的

标定 prompt（`CALIB`）和待测 prompt 不是同一段文本，所以那不是"粒度之争"，
而是"现算 vs 迁移"。要判定粒度，必须固定标定样本、只改粒度；要判定迁移，
必须固定粒度、只改样本。这个脚本把两件事分开测。

## 四个组合

    per-layer   + 现算   oracle 上界参照
    per-channel + 现算   oracle 上界参照
    per-layer   + 迁移   真部署时的粗粒度
    per-channel + 迁移   当前引擎的做法

"迁移"用的 scale 一律由 `e8` 提供（它只标定了 `CALIB`）：per-channel 直接用
`e8._k_scale_t[li]` / `e8._v_scale_t[li]`；per-layer 取同一张量的最大值
（= 该层 absmax/127），**同源同标定样本**，只有粒度不同。

## 判据

* oracle 两列：per-channel 必须 ≤ per-layer —— 数学上必然，用来验证代码没错；
* 迁移两列：若 per-channel 明显差于 per-layer，说明细化粒度放大了"标定样本不
  代表性"的风险。那是一个真结论（要么多标定几条，要么给 scale 加保护），
  不是我代码里的 bug。
"""
from __future__ import annotations

import argparse

import torch
from transformers import AutoTokenizer

import engine as E
import paged_attn as P
from calib_text import CALIB_LONG, CALIB_SHORT

CALIB = CALIB_SHORT
HELD_OUT = (
    "请用一句话介绍你自己。",
    "KV cache 的作用是什么？",
    "写一个 Python 函数，把列表里的偶数挑出来。",
)


def rel(x: torch.Tensor, y: torch.Tensor) -> float:
    return float((x.float() - y.float()).abs().mean()
                 / x.float().abs().mean().clamp_min(1e-9))


def roundtrip(x: torch.Tensor, scale) -> tuple[float, float]:
    """用给定 scale 量化→反量化，返回 (相对误差, 截断率)。"""
    s = scale if torch.is_tensor(scale) else torch.tensor(
        float(scale), device=x.device)
    q = x.float() / s
    clip = float((q.abs() > 127.5).float().mean())
    deq = torch.clamp(q.round(), -127, 127) * s
    return rel(x, deq), clip


def read_kv(eng, li: int, ids: list[int], block_size: int):  # noqa: ANN001
    """跑一次 prefill，返回该层前 len(ids) 个位置的 (k, v)，形状 (L, hkv, d)。"""
    nb = -(-len(ids) // block_size)
    eng.prefill(0, ids, 0, list(range(nb)))
    torch.cuda.synchronize()
    L, hkv, d = len(ids), eng.n_kv_heads, eng.head_dim
    k = eng.pool_k[li][:nb].reshape(-1, hkv, d)[:L].float()
    v = eng.pool_v[li][:nb].reshape(-1, hkv, d)[:L].float()
    return k, v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--blocks", type=int, default=64)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--layers", type=str, default="0,8,23")
    ap.add_argument("--calib", choices=("short", "long"), default="short",
                    help="short = 10 token（容易低估 absmax）· long = 约 200 token")
    ap.add_argument("--margin", type=float, default=1.0,
                    help="给迁移的 scale 乘一个安全系数（>1 少截断、多噪声）")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    calib_text = CALIB if args.calib == "short" else CALIB_LONG
    calib = tok(calib_text, return_tensors=None)["input_ids"]
    texts = [tok(t, return_tensors=None)["input_ids"] for t in HELD_OUT]
    layers = [int(x) for x in args.layers.split(",")]

    e16 = E.PagedEngine(args.model, num_blocks=args.blocks,
                        block_size=args.block_size, max_rows=1, kv_dtype="fp16")
    e8 = E.PagedEngine(args.model, num_blocks=args.blocks,
                       block_size=args.block_size, max_rows=1, kv_dtype="int8")
    e8.calibrate(calib)

    print(f"标定 {len(calib)} token（{'短' if args.calib == 'short' else '长'}样本） · "
          f"待测 {len(texts)} 条（都未参与标定） · 安全系数 ×{args.margin:g} · "
          f"{e8.n_kv_heads} KV 头 × dim {e8.head_dim} = "
          f"{e8.n_kv_heads * e8.head_dim} 个通道/层\n")

    rows = []
    worst = {"k_or_l": 0.0, "k_or_c": 0.0, "v_or_l": 0.0, "v_or_c": 0.0,
             "k_tr_l": 0.0, "k_tr_c": 0.0, "v_tr_l": 0.0, "v_tr_c": 0.0}
    clipped = 0.0

    for li in layers:
        # 迁移用的 scale：只来自标定样本（就是引擎里那一套）
        ks_t, vs_t = e8._k_scale_t[li] * args.margin, e8._v_scale_t[li] * args.margin
        ks_pt = float(ks_t.max())      # 与 per-channel 同源的 per-layer
        vs_pt = float(vs_t.max())

        for ids in texts:
            k, v = read_kv(e16, li, ids, args.block_size)

            # ---- 现算（oracle）：在这批待测数据上取 absmax ----
            k_or_l, _ = roundtrip(k, P.absmax_scale(k.half()))
            k_or_c, _ = roundtrip(k, P.channel_scale(k.half()))
            v_or_l, _ = roundtrip(v, P.absmax_scale(v.half()))
            v_or_c, _ = roundtrip(v, P.channel_scale(v.half()))

            # ---- 迁移：scale 固定为标定样本算出来的 ----
            k_tr_l, ckl = roundtrip(k, ks_pt)
            k_tr_c, ckc = roundtrip(k, ks_t)
            v_tr_l, cvl = roundtrip(v, vs_pt)
            v_tr_c, cvc = roundtrip(v, vs_t)
            clipped = max(clipped, ckl, ckc, cvl, cvc)

            worst["k_or_l"] = max(worst["k_or_l"], k_or_l)
            worst["k_or_c"] = max(worst["k_or_c"], k_or_c)
            worst["v_or_l"] = max(worst["v_or_l"], v_or_l)
            worst["v_or_c"] = max(worst["v_or_c"], v_or_c)
            worst["k_tr_l"] = max(worst["k_tr_l"], k_tr_l)
            worst["k_tr_c"] = max(worst["k_tr_c"], k_tr_c)
            worst["v_tr_l"] = max(worst["v_tr_l"], v_tr_l)
            worst["v_tr_c"] = max(worst["v_tr_c"], v_tr_c)

        rows.append(li)

    def pct(x: float) -> str:
        return f"{x * 100:6.2f}%"

    print("现算（oracle：scale 用在它自己那批数据上；只能当理论上界，不代表能部署）")
    print(f"  {'':>4} {'K per-layer':>12} {'K per-chan':>11} | "
          f"{'V per-layer':>12} {'V per-chan':>11}")
    print(f"  {'最差':>4} {pct(worst['k_or_l'])} {pct(worst['k_or_c'])} | "
          f"{pct(worst['v_or_l'])} {pct(worst['v_or_c'])}")

    print("\n迁移（scale 只来自标定 prompt —— 这才是真部署时的精度）")
    print(f"  {'K per-layer':>12} {'K per-chan':>11} | {'V per-layer':>12} "
          f"{'V per-chan':>11}")
    print(f"  {pct(worst['k_tr_l'])} {pct(worst['k_tr_c'])} | "
          f"{pct(worst['v_tr_l'])} {pct(worst['v_tr_c'])}")

    print("\n=== 判定 ===")
    ok_k = worst["k_or_c"] <= worst["k_or_l"] + 1e-12
    ok_v = worst["v_or_c"] <= worst["v_or_l"] + 1e-12
    print(f"  现算下细粒度更优（数学必然）: K {'✅' if ok_k else '❌'} · "
          f"V {'✅' if ok_v else '❌'}")
    if not (ok_k and ok_v):
        print("  ❌ 现算下细粒度反而更差 = 量化代码有 bug（通道维取错/广播错）")
        return 1
    print(f"  迁移时最大截断率 {clipped * 100:.4f}%"
          f"{'（无截断：误差全部来自步长）' if clipped == 0 else '（有截断：scale 偏小）'}")
    for name, a, b in (("K", worst["k_tr_l"], worst["k_tr_c"]),
                       ("V", worst["v_tr_l"], worst["v_tr_c"])):
        verdict = "细粒度更好" if b <= a else "粗粒度更稳（标定样本不代表性）"
        print(f"  {name} 迁移：per-layer {a * 100:5.2f}% vs per-channel "
              f"{b * 100:5.2f}% → {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
