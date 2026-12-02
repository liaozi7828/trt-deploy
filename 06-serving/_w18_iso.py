"""_w18_iso.py —— 把 int8 KV 链路拆成两段单独验，定位 85% 误差到底出在哪。

`_w17_logits.py` 判定是 B（算错了），但"算错"可能发生在三处：
  ① 量化本身（quantize_kv / 反量化方向）
  ② 写入池子（write_tokens 的块表/偏移/转置）
  ③ 读回来算 attention（gather_sdpa 的 int8 分支）
这个脚本用**真实的 KV 数据**（从 fp16 引擎的池子里取，不是随机数）分别验 ①②③：

  第 1 段：k → 量化 → 反量化，看相对误差（只验 scale 和方向）
  第 2 段：把量化结果写进 int8 池，再读出来，比对是否等于量化前的 int8 张量（验写入）
  第 3 段：同样的 q，在 fp16 池和 int8 池上各算一次 attention，比对输出（验读取）

用法：
    ~/.venvs/torch/bin/python _w18_iso.py --model "$M"
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoTokenizer

import engine as E
import paged_attn as P
from calib_text import CALIB_LONG

PROMPT = "请用一句话介绍你自己。"
# 标定样本用长的：`_w20_gran.py` 证明了 10 token 的样本会让 V 的 per-channel
# absmax 被低估 13%，那不是"代码错"而是"标定不够"，会把这个隔离实验的
# 结论带偏。这里要测的是**量化链路本身**，所以标定必须充分。
CALIB = CALIB_LONG


def rel(x: torch.Tensor, y: torch.Tensor) -> float:
    return float((x.float() - y.float()).abs().mean() / x.float().abs().mean().clamp_min(1e-9))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--blocks", type=int, default=64)
    ap.add_argument("--block-size", type=int, default=16)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok(PROMPT, return_tensors=None)["input_ids"]
    calib = tok(CALIB, return_tensors=None)["input_ids"]
    nb = (len(ids) + args.block_size - 1) // args.block_size
    blocks = list(range(nb))

    e16 = E.PagedEngine(args.model, num_blocks=args.blocks,
                        block_size=args.block_size, max_rows=1, kv_dtype="fp16")
    e8 = E.PagedEngine(args.model, num_blocks=args.blocks,
                       block_size=args.block_size, max_rows=1, kv_dtype="int8")
    e8.calibrate(calib)

    # 真实 KV：fp16 引擎跑完 prefill，池子里躺着这段 prompt 的 K/V
    e16.prefill(0, ids, 0, blocks)
    torch.cuda.synchronize()
    L, hkv, d, bs = len(ids), e16.n_kv_heads, e16.head_dim, args.block_size
    print(f"prompt {L} token · {hkv} KV 头 · head_dim {d} · block {bs}\n")

    worst = {"q1": 0.0, "q2": 0.0, "q3": 0.0, "ctrl": 0.0}
    for li in (0, 8, 23):
        k = e16.pool_k[li][:nb].reshape(-1, hkv, d)[:L].float()
        v = e16.pool_v[li][:nb].reshape(-1, hkv, d)[:L].float()
        ks, vs = e8._scales(li)          # 两个都是 (hkv, d) 张量（per-channel）
        assert ks is not None and vs is not None, "刚标定过，int8 引擎不该给出 None"

        # ---- 第 1 段：量化 → 反量化 ----
        kq, vq, clip = P.quantize_kv(k, v, ks, vs)
        e1k = rel(k, kq.float() * ks)
        e1v = rel(v, vq.float() * vs)

        # V 到底要不要 per-channel？留一条**退回 per-layer 标量**的对照路径，
        # 用同一批真实数据当场算一遍 —— 这个决定不该靠"K 需要、V 大概也需要"
        # 的猜测。（当前引擎两个都是 per-channel；这行只用于记录差距。）
        vs_layer = P.absmax_scale(v.half())
        vq_l = torch.clamp((v / vs_layer).round(), -127, 127)
        e1v_layer = rel(v, vq_l * vs_layer)

        # ---- 第 2 段：写进 int8 池再读回来 ----
        pool_k = torch.zeros((args.blocks, bs, hkv, d), dtype=torch.int8, device=k.device)
        pool_v = torch.zeros_like(pool_k)
        bt = torch.arange(args.blocks, dtype=torch.int32, device=k.device).view(1, -1)
        P.write_tokens(pool_k, pool_v, bt, 0, 0, k.half(), v.half(), bs, ks, vs)
        back_k = pool_k[:nb].reshape(-1, hkv, d)[:L]
        e2k = float((back_k != kq).float().mean())

        # ---- 第 3 段：同一个 q，fp16 池 vs int8 池 ----
        gen = torch.Generator(device=k.device).manual_seed(0)
        q = torch.randn((1, e16.n_heads, 1, d), generator=gen,
                        dtype=torch.float16, device=k.device)
        pk16 = torch.zeros((args.blocks, bs, hkv, d), dtype=torch.float16, device=k.device)
        pv16 = torch.zeros_like(pk16)
        P.write_tokens(pk16, pv16, bt, 0, 0, k.half(), v.half(), bs)
        seq = torch.tensor([L], dtype=torch.int32, device=k.device)
        o16 = P.gather_sdpa(q, pk16, pv16, bt, seq, bs, e16.scale)
        o8 = P.gather_sdpa(q, pool_k, pool_v, bt, seq, bs, e16.scale, ks, vs)
        e3 = rel(o16, o8)

        # ---- 对照组：把**同样大小的高斯噪声**加在 fp16 的 K/V 上 ----
        # 为什么需要它：attention 输出是 Σp·v，相邻项的抵消会让"输出的相对
        # 误差"天然大于"输入的相对误差"（放大倍数取决于抵消有多狠）。
        # 所以"K 只错 1%、输出却错 11%"**不能直接判定为读错了**。要判定，
        # 就拿同样幅度的高斯噪声走同一条 fp16 路径：如果量化组的误差和噪声组
        # 同量级，说明量化只是在扮演"随机扰动"，读路径没问题。
        gn = torch.Generator(device=k.device).manual_seed(1)
        kn = (k * (1 + e1k * torch.randn(k.shape, generator=gn, device=k.device))).half()
        vn = (v * (1 + e1v * torch.randn(v.shape, generator=gn, device=k.device))).half()
        pkn = torch.zeros_like(pk16)
        pvn = torch.zeros_like(pv16)
        P.write_tokens(pkn, pvn, bt, 0, 0, kn, vn, bs)
        o_n = P.gather_sdpa(q, pkn, pvn, bt, seq, bs, e16.scale)
        e3n = rel(o16, o_n)

        print(f"L{li:>2} ①量化往返 K {e1k * 100:5.2f}% V {e1v * 100:5.2f}%"
              f"（V 退回 per-layer 是 {e1v_layer * 100:5.2f}%） · "
              f"②写入不一致率 {e2k * 100:5.2f}% · ③attention 输出 {e3 * 100:6.2f}%"
              f"（同幅度高斯噪声对照 {e3n * 100:5.2f}%）")
        worst["q1"] = max(worst["q1"], e1k, e1v)
        worst["q2"] = max(worst["q2"], e2k)
        worst["q3"] = max(worst["q3"], e3)
        worst["ctrl"] = max(worst["ctrl"], e3n)

    print("\n=== 定位 ===")
    print(f"  ①量化往返 最差 {worst['q1'] * 100:.2f}%  （应 <3%）")
    print(f"  ②写入       最差 {worst['q2'] * 100:.2f}%  （应 0.00%）")
    print(f"  ③attention  最差 {worst['q3'] * 100:.2f}%  "
          f"· 高斯噪声对照 {worst['ctrl'] * 100:.2f}%")
    # 判定用"量化 vs 同幅度噪声"的比值，而不是一个拍脑袋的绝对阈值：
    # 比值 ≈1 说明量化的效果就是纯随机扰动（读路径无 bug），
    # 比值远大于 1 才说明存在结构性错误（scale 方向、用错层的 scale 等）。
    ratio = worst["q3"] / max(worst["ctrl"], 1e-9)
    print(f"  量化/噪声 比值 {ratio:.2f}×（<2× 视为正常放大）")
    if worst["q2"] > 0:
        print("  ❌ 写入段就错了：write_tokens 的块号/偏移/量化有问题")
    elif ratio >= 2.0:
        print("  ❌ 读取段错：gather_sdpa 的 int8 分支（scale 方向 / 反量化位置）")
    elif worst["q1"] > 0.05:
        print("  ❌ 量化本身误差过大：scale 粒度不够，或标定样本太短（跑 _w20_gran.py 分粒度/迁移）")
    else:
        print("  ✅ 量化链路（量化→写入→读回）都在预期内。")
        print("     历史上这里出现过 85% 的 logits 误差，根因不在量化，而在 "
              "gather_sdpa 只上了 padding mask、漏了 causal mask（q_len>1 时偷看未来）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
