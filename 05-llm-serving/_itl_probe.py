#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""_itl_probe.py —— 单个 (batch, 行长) 配置下的 graph 步时，一次进程只测一个点。

为什么不在一个进程里扫完 5 个 batch：
    m0f 的教训 —— 同一个点，汇总运行里 7.684 ms、单独跑 5.987 ms。
    显存池增长、cuBLAS 启发式、上一次捕获留下的状态都会污染后面的点。
    所以这里一次进程只测一个 B，外层脚本开新进程跑 3 次。

口径（与项目里其它测量一致）：
    先预热 5 步，再分 3 块、每块 32 步，**每块一次 synchronize()**，
    取 3 块的中位数为这个点的 ITL；不用"每步一次 sync"（那会把 CPU 往返算进 ITL）。

输出一行 JSON，便于外层聚合。
"""
from __future__ import annotations

import argparse
import json
import inspect
import statistics
import time

import torch

FILLER = "The quick brown fox jumps over the lazy dog. " * 400
BLOCK = 32
NBLOCK = 3
WARM = 5


def out_cache(out):
    c = getattr(out, "cache", None)
    if c is None:
        c = getattr(out, "past_key_values", None)
    return c


def fwd(model, ids, cache, pos, v5: bool, keep: int | None = None):
    kw = {"input_ids": ids, "cache_position": pos}
    kw["cache" if v5 else "past_key_values"] = cache
    if keep is not None:
        kw["logits_to_keep"] = keep
    return model(**kw)


def can_keep(model) -> bool:
    """transformers 支持 logits_to_keep 时，prefill 只算最后一个位置的 logits。

    不加这个的话，prefill 的 logits 是 [B, seq, 151936]，fp16 下**每行 155 MB**
    （512 × 151936 × 2 B），batch 24 就要 3.7 GB、batch 48 直接 OOM。
    真实服务里没人会留整段 logits，所以这不是"省内存的小技巧"，而是把测量
    摆回真实路径上。
    """
    import inspect
    try:
        params = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return False
    return "logits_to_keep" in params


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

    v5 = int(transformers.__version__.split(".")[0]) >= 5
    tok = AutoTokenizer.from_pretrained(args.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16)
    model = model.cuda().eval()

    B = args.batch
    L = args.prompt_len
    max_len = L + args.max_new + 8

    base = tok(FILLER, return_tensors="pt").input_ids[0]
    one = base[:L].reshape(1, -1).cuda()
    L = one.shape[1]
    ids = one.repeat(B, 1)

    sig = inspect.signature(StaticCache.__init__).parameters
    want = {"config": model.config, "max_cache_len": max_len}
    cache = StaticCache(**{k: v for k, v in want.items() if k in sig})

    dev = ids.device
    keep = 1 if can_keep(model) else None
    with torch.no_grad():
        out = fwd(model, ids, cache, torch.arange(L, device=dev), v5, keep)
        cache = out_cache(out)
        nxt = out.logits[:, -1, :].argmax(-1, keepdim=True)

        st_ids = torch.zeros(B, 1, dtype=torch.long, device=dev)
        st_pos = torch.zeros(B, dtype=torch.long, device=dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            st_out = fwd(model, st_ids, cache, st_pos, v5, keep)

        # 预热（不计时）
        for i in range(WARM):
            st_ids.copy_(nxt)
            st_pos.fill_(L + i)
            g.replay()
        torch.cuda.synchronize()

        blocks = []
        for _ in range(NBLOCK):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(BLOCK):
                st_ids.copy_(nxt)
                st_pos.fill_(L + i)
                g.replay()
            torch.cuda.synchronize()
            blocks.append((time.perf_counter() - t0) * 1000 / BLOCK)
            nxt = st_out.logits[:, -1, :].argmax(-1, keepdim=True)

    rec = {
        "batch": B,
        "prompt_len": L,
        "max_new": args.max_new,
        "itl_ms": statistics.median(blocks),
        "blocks_ms": [round(x, 3) for x in blocks],
        "spread_pct": round((max(blocks) - min(blocks)) / statistics.median(blocks) * 100, 2),
        "tok_per_s": round(B * 1000 / statistics.median(blocks), 1),
        "peak_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
        "keep_last_logits": keep is not None,
        "tag": args.tag,
    }
    print(json.dumps(rec, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
