"""_w17_logits.py —— int8 KV 的 logits 级对比：到底是"掉点"还是"算错"。

`_w15_int8.py` 只报逐位一致率（11.5%），但那个指标分不清两件事：
  A. 量化噪声让 logits 偏了 1%，greedy 在近似并列处翻车（**可接受**，是精度账）；
  B. 代码路径算错了，logits 偏了 50%（**不可接受**，是 bug）。

这个脚本用 `lm_head` 的 forward hook 把 prefill 的 logits 抓下来，直接比：
  · 相对误差 = mean|Δlogit| / mean|logit|
  · top-5 token 是否重叠
  · 前 3 个候选的 logit 间距（判断"是不是本来就并列"）

判据：相对误差 < 5% 视为 A（掉点），> 20% 视为 B（bug）。

用法：
    ~/.venvs/torch/bin/python _w17_logits.py --model "$M"
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoTokenizer

import engine as E
from calib_text import CALIB_LONG

PROMPT = "请用一句话介绍你自己。"
CALIB = CALIB_LONG       # 短样本会把 per-channel 的 absmax 估小（见 _w20_gran.py）


def prefill_logits(eng, ids: list[int], blocks: list[int]) -> torch.Tensor:
    """跑一次 prefill，用 hook 抓 lm_head 的输出（= logits）。"""
    grabbed: dict[str, torch.Tensor] = {}

    def hook(_m, _i, o):
        grabbed["logits"] = o.detach().clone()

    h = eng.model.lm_head.register_forward_hook(hook)
    try:
        eng.prefill(0, ids, 0, blocks)
    finally:
        h.remove()
    return grabbed["logits"][0, -1].float()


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
    torch.cuda.synchronize()

    print(f"prompt「{PROMPT}」→ {len(ids)} token · {nb} 块\n")

    a = prefill_logits(e16, ids, blocks)
    b = prefill_logits(e8, ids, blocks)

    rel = float((a - b).abs().mean() / a.abs().mean())
    print("=== logits 对比（prefill 最后一个位置） ===")
    print(f"  mean|logit| {a.abs().mean():.4f} · mean|Δ| {(a - b).abs().mean():.4f} · "
          f"相对误差 {rel * 100:.2f}%")
    print(f"  max|Δ| {(a - b).abs().max():.4f} · "
          f"corr {float(torch.corrcoef(torch.stack([a, b]))[0, 1]):.6f}")

    ta = a.topk(5).indices.tolist()
    tb = b.topk(5).indices.tolist()
    print(f"  fp16  top5 {ta} → {[tok.decode([t]) for t in ta]}")
    print(f"  int8  top5 {tb} → {[tok.decode([t]) for t in tb]}")
    print(f"  重叠 {len(set(ta) & set(tb))}/5")

    v, i = a.topk(3)
    print(f"  fp16 前三名 logit {[round(float(x), 3) for x in v]} "
          f"（间距 {float(v[0] - v[1]):.3f} / {float(v[1] - v[2]):.3f}）")
    w = b.topk(3)
    print(f"  int8 前三名 logit {[round(float(x), 3) for x in w.values]}")

    print("\n=== 判定 ===")
    if rel < 0.05:
        print("  ✅ A：量化噪声级别（<5%）。token 变了是 greedy 在并列处翻车，属精度账。")
    elif rel < 0.20:
        print("  ⚠️ 中间地带：5%–20%。要么 scale 粒度不够，要么有轻微实现偏差，需进一步定位。")
    else:
        print("  ❌ B：>20%，这不是精度账，是代码算错了 —— 去查 kernel/写入/scale 方向。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
