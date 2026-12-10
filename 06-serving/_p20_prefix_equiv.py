"""前缀命中路径的等价性：同一 prompt 先生成一次（缓存空），再生成一次（命中）。

检查的是 `_adopt_prefix` 这条新路径：第二条请求在第 2 步才补查缓存、拿到
192 个 token 的共享块，然后只 prefill 剩下 64 个 token。若它的 token 序列
与"什么都不命中、整段重算"的第一条不同，说明补查破坏了 KV。

用法：
    bash run.sh p6 _p20_prefix_equiv.py --model ... --runs 3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--num-blocks", type=int, default=2048)
    args = ap.parse_args()

    import torch
    from engine import PagedEngine
    from runtime import RuntimeConfig, ServingRuntime

    eng = PagedEngine(args.model, num_blocks=args.num_blocks, block_size=16,
                      max_rows=8)
    eng.capture((1, 2))
    rt = ServingRuntime(eng, RuntimeConfig(
        num_blocks=args.num_blocks, block_size=16, max_running=8,
        max_prefill_tokens=1024, default_max_new=args.max_new,
        admit_mode="continuous", prefix_cache=True))

    prompt = list(range(1000, 1000 + args.prompt_len))

    def drain(handles):
        while any(not h.done for h in handles):
            rt.step_once()

    outs: list[list[int]] = []
    hits: list[int] = []
    for _ in range(args.runs):
        h = rt.submit(prompt, max_new=args.max_new)
        drain([h])
        outs.append(list(h.tokens))
        hits.append(int(getattr(h, "prefix_hit", 0)))
        rt.sched.waiting.clear() if False else None

    ok = all(o == outs[0] for o in outs[1:])
    print(f"prompt {args.prompt_len} / max_new {args.max_new} / {args.runs} 次")
    print(f"  每次 token 数：{[len(o) for o in outs]}")
    print(f"  token 一致：{ok}   {outs[0][:8]} … {outs[0][-4:]}")
    print(f"  第 2 次起 prefix_hit（token 数）：{hits}")
    print(f"  前缀缓存命中统计 n_prefix_hit_tokens={rt.sched.n_prefix_hit_tokens}")
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
