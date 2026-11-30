"""_w8_prefix_dbg.py —— 定位"前缀缓存开着反而慢 10 倍"的根因。

只做一件事：同一条 512 token 的 prompt 连发两次（串行，中间把前一条跑完），
打印每条的 TTFT、`num_computed`（命中长度）、以及一步 prefill 的耗时。
再关掉缓存重复一次做对照。

判读方法：
  · 命中时 `num_computed` 应该 = 512（满块对齐后是 512）；
  · 若 TTFT 仍然和"没命中"一样大，说明**命中长度没被用上**（prefill 白算了）；
  · 若 TTFT 更大，说明开销在"命中之后的那条路径"上（CoW / 块表重建 / kernel 参数）。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run(model: str, prefix_cache: bool, prompt_len: int = 512) -> None:
    from engine import PagedEngine
    from runtime import RuntimeConfig, ServingRuntime

    eng = PagedEngine(model, num_blocks=2048, block_size=16, max_rows=4)
    cfg = RuntimeConfig(num_blocks=2048, block_size=16, max_running=16,
                        prefix_cache=prefix_cache, default_max_new=4,
                        eos_token=getattr(eng.tokenizer, "eos_token_id", None))
    rt = ServingRuntime(eng, cfg)

    # 用同一段文本反复 encode 到目标长度，保证两次 prompt 逐 token 相同
    base = eng.tokenizer("人工智能推理系统需要在显存和带宽之间做权衡。" * 20)["input_ids"]
    ids = (list(base) * ((prompt_len // max(len(base), 1)) + 2))[:prompt_len]

    print(f"=== prefix_cache={prefix_cache} · prompt {len(ids)} token ===")
    for k in range(3):
        t0 = time.perf_counter()
        h = rt.submit(ids, max_new=4)
        rt.run_until_idle()
        rt.wait_done(h, 30.0)
        dt = (time.perf_counter() - t0) * 1000
        req = rt._reqs[h.rid]
        print(f"  #{k} TTFT={h.ttft_ms:7.1f}ms  wall={dt:7.1f}ms  "
              f"prefix_hit={getattr(req, 'prefix_hit', -1)}  "
              f"n_blocks={len(getattr(req, 'blocks', []) or [])}")
    print(f"  缓存累计命中 token = {rt.sched.n_prefix_hit_tokens}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-len", type=int, default=512)
    args = ap.parse_args()
    run(args.model, True, args.prompt_len)
    run(args.model, False, args.prompt_len)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
