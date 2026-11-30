"""_w15_int8.py —— int8 KV 的三本账：显存省多少、精度掉多少、速度快多少。

为什么要单独一个脚本，而不是在 `run_bench.py` 里加一列：
吞吐那一列几乎不会变（decode 是权重带宽 bound，KV 只占其中一小部分），
**真正的账是"省下的显存换多少精度"**，而那是逐 token 对比，不是计时。

口径（三条都必须满足，否则数字没意义）：
  ① 两个引擎都是**同一个进程**里建的，模型权重只加载一次；
  ② 同一批 prompt、同一份 greedy 解码（argmax），逐 token 比对；
  ③ 计时**交替**做（fp16 / int8 / fp16 / …），不是先跑完一个再跑另一个 ——
     笔记本 GPU 的时钟会漂移，顺序执行会把漂移算进比值。

用法：
    ~/.venvs/torch/bin/python _w15_int8.py --model "$M"
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch
from transformers import AutoTokenizer

import engine as E
from calib_text import CALIB_LONG

PROMPTS = [
    "请用一句话介绍你自己。",
    "把下面这句话翻译成英文：今天天气很好。",
    "用三句话解释什么是 KV cache。",
    "写一个 Python 函数，返回列表中第二大的元素。",
]
# 标定样本用长的（约 200 token）：10 token 的样本会把 per-channel 的 absmax
# 估小、撞上 ±127 钳位（实测 V 误差 11%、截断率 13%），那样这个脚本测出来的
# 就不是"int8 的精度"而是"标定不够的精度"。见 `_w20_gran.py`。
CALIB = CALIB_LONG


def gen(eng, ids: list[int], steps: int, blocks: list[int]) -> list[int]:
    """一次 prefill + 逐步 decode，返回 greedy 出来的 token。"""
    out = [eng.prefill(0, ids, 0, blocks)]
    for i in range(1, steps):
        out.append(eng.decode([0], [out[-1]], [len(ids) + i - 1], [blocks])[0])
    return out


def bench_step_ms(eng, ids: list[int], blocks: list[int], steps: int = 24) -> float:
    """单行 decode 一步的墙钟（含一次 sync），返回中位数 ms。"""
    tok = eng.prefill(0, ids, 0, blocks)
    L = len(ids)
    pos = L
    eng.decode([0], [tok], [pos], [blocks])
    torch.cuda.synchronize()
    ts = []
    for _ in range(steps):
        t0 = time.perf_counter()
        tok = eng.decode([0], [tok], [pos], [blocks])[0]
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
        pos += 1
    return statistics.median(ts)


def prefill_logits(eng, ids: list[int], blocks: list[int]) -> torch.Tensor:
    """跑一次 prefill，返回**每个位置**的 logits `(T, vocab)`。

    `eng.prefill()` 只返回最后一个位置的 argmax，做 teacher-forced 比对不够用，
    所以挂一个 `lm_head` 的 forward hook 把整段 logits 截下来
    （hook 不影响前向本身的数值）。
    """
    caught: dict[str, torch.Tensor] = {}

    def _grab(_m, _inp, out):
        caught["x"] = out.detach()

    h = eng.model.lm_head.register_forward_hook(_grab)
    try:
        eng.prefill(0, ids, 0, blocks)
    finally:
        h.remove()
    if "x" not in caught:
        raise RuntimeError("没抓到 logits：lm_head 的 hook 没触发？")
    return caught["x"][0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--blocks", type=int, default=256)
    ap.add_argument("--block-size", type=int, default=16)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    prompts = [tok(p, return_tensors=None)["input_ids"] for p in PROMPTS]
    calib = tok(CALIB, return_tensors=None)["input_ids"]
    steps = args.steps

    print(f"模型 {args.model}")
    print(f"prompt {len(prompts)} 条 · greedy {steps} token · 池 {args.blocks} 块 × {args.block_size}\n")

    common = dict(model_path=args.model, num_blocks=args.blocks,
                  block_size=args.block_size, max_rows=1)

    e16 = E.PagedEngine(kv_dtype="fp16", **common)
    e8 = E.PagedEngine(kv_dtype="int8", **common)

    print("=== 1. 显存账（纯算术，与显卡无关） ===")
    print(f"  fp16 池 {e16.kv_mib():8.2f} MiB · {e16.quant.describe(e16.num_layers, e16.n_kv_heads, e16.head_dim)}")
    print(f"  int8 池 {e8.kv_mib():8.2f} MiB · {e8.quant.describe(e8.num_layers, e8.n_kv_heads, e8.head_dim)}")
    print(f"  省 {e16.kv_mib() - e8.kv_mib():.2f} MiB · 同样显存能多放 "
          f"{e16.kv_mib() / e8.kv_mib():.2f}× 的 token\n")

    print("=== 2. 标定（在线：跑一条真实 prompt 取 absmax） ===")
    t0 = time.perf_counter()
    e8.calibrate(calib)
    klen = e8.quant.k_scale_flat(0)
    print(f"  标定耗时 {(time.perf_counter() - t0) * 1000:.1f} ms · "
          f"粒度 {e8.quant.granularity} · "
          f"k_scale 中位 {statistics.median(klen):.3e} · "
          f"截断率 {e8.quant.clipped_ratio * 100:.4f}%")
    kmax = [max(e8.quant.k_scale_flat(li)) for li in range(e8.num_layers)]
    kmin = [min(e8.quant.k_scale_flat(li)) for li in range(e8.num_layers)]
    print(f"  每层最大 k absmax {max(kmax) * 127:.3f} · 每层最小 k absmax "
          f"{min(kmin) * 127:.4f}（差 {max(kmax) / min(kmin):.1f}×）")
    vflat = [x for li in range(e8.num_layers) for x in e8.quant.v_scale_flat(li)]
    print(f"  v scale 范围 {min(vflat) * 127:.4f} … {max(vflat) * 127:.3f}"
          f"（per-channel，{len(vflat)} 个）\n")

    print("=== 3. 精度账（同一进程、同一 prompt、逐 token 比对） ===")
    exact = 0
    total = 0
    rows = []
    for ids in prompts:
        nb = (len(ids) + steps + args.block_size - 1) // args.block_size + 1
        if nb > args.blocks:
            raise SystemExit(f"prompt 太长：需要 {nb} 块 > 池 {args.blocks} 块")
        blocks = list(range(nb))
        a = gen(e16, ids, steps, blocks)
        b = gen(e8, ids, steps, blocks)
        same = sum(1 for x, y in zip(a, b) if x == y)
        first_bad = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        exact += same
        total += len(a)
        rows.append((len(ids), same, len(a), first_bad))
        txt = tok.decode(b, skip_special_tokens=True)[:34].replace("\n", " ")
        print(f"  len={len(ids):3d} 逐位一致 {same:2d}/{len(a):2d} · "
              f"首个不同位置 {first_bad if first_bad is not None else '无':>4} · int8 输出「{txt}」")
    print(f"  合计 {exact}/{total} = {exact / total * 100:.1f}% 逐位一致")
    print("  说明：greedy 下只要有一个 token 不同，后面就可能整段走岔 —— "
          "所以「逐位一致率」是**下界**，不是精度损失的真值；\n"
          "        真值看下面 3b 的 teacher-forced 指标。\n")

    print("=== 3b. teacher-forced 指标（不给模型走岔的机会，直接比 logits） ===")
    print("  逐位一致率被 greedy 的分支放大/掩盖，看不见真实的量化损伤。"
          "同一段 prompt 喂一遍，\n  比较**同一位置**的 logits：top-1 一致率、"
          "top-5 命中率、相对误差、KL。")
    agree1 = []
    agree5 = []
    rels = []
    kls = []
    for ids in prompts:
        nb = (len(ids) + steps + args.block_size - 1) // args.block_size + 1
        blocks = list(range(nb))
        l16 = prefill_logits(e16, ids, blocks)
        l8 = prefill_logits(e8, ids, blocks)
        a1 = (l16.argmax(-1) == l8.argmax(-1)).float().mean().item()
        top5 = l16.topk(5, dim=-1).indices
        a5 = (top5 == l8.argmax(-1, keepdim=True)).any(-1).float().mean().item()
        rl = (l16 - l8).abs().mean().item() / l16.abs().mean().item()
        p = torch.log_softmax(l16.float(), -1)
        q = torch.log_softmax(l8.float(), -1)
        kl = (p.exp() * (p - q)).sum(-1).mean().item()
        agree1.append(a1)
        agree5.append(a5)
        rels.append(rl)
        kls.append(kl)
        print(f"  len={len(ids):3d} top-1 一致 {a1 * 100:5.1f}% · top-5 命中 "
              f"{a5 * 100:5.1f}% · logits 相对误差 {rl * 100:5.2f}% · KL {kl:.4f}")
    print(f"  合计 top-1 {statistics.mean(agree1) * 100:.1f}% · "
          f"top-5 {statistics.mean(agree5) * 100:.1f}% · "
          f"相对误差 {statistics.mean(rels) * 100:.2f}% · "
          f"KL {statistics.mean(kls):.4f}\n")

    print("=== 4. 速度账（交替计时，抵消时钟漂移） ===")
    ids = prompts[0]
    nb = (len(ids) + steps + args.block_size - 1) // args.block_size + 1
    blocks = list(range(nb))
    t16, t8 = [], []
    for k in range(3):
        if k % 2 == 0:
            t16.append(bench_step_ms(e16, ids, blocks))
            t8.append(bench_step_ms(e8, ids, blocks))
        else:
            t8.append(bench_step_ms(e8, ids, blocks))
            t16.append(bench_step_ms(e16, ids, blocks))
    m16, m8 = statistics.median(t16), statistics.median(t8)
    print(f"  fp16 KV {m16:6.2f} ms/步 · int8 KV {m8:6.2f} ms/步 · 比值 {m16 / m8:.3f}×"
          f"（>1 表示 int8 更快）")
    print(f"  逐轮 fp16 {[round(x, 2) for x in t16]} · int8 {[round(x, 2) for x in t8]}")
    print("\n  为什么快不快：单行 decode 是**权重带宽 bound**（942 MB/步），"
          "KV 读取只占几十 MB。\n"
          "        所以 int8 KV 的价值在「同样显存装更多并发」，不在「单行更快」——"
          "这一条要用 batch 结论去证，不能用单行。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
