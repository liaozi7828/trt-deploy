"""_w12_stepdbg.py —— 逐 step 计时，定位"前缀缓存开着反而更慢"。

两组（cache on/off）做同一件事：一次性提交 N 条**共享 512 token 前缀**的请求，
然后手动一步步驱动调度器，把每一步的（耗时、在跑行数、是否 prefill）记下来。

判读：
  · `hit` 列给出每条请求的 prefix_hit，先确认缓存到底有没有命中；
  · 若 decode 步的耗时 on 明显大于 off，问题在 CoW/块表，而不在 prefill。
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def bench(model: str, prefix_cache: bool, n_req: int = 12, plen: int = 512) -> None:
    from engine import PagedEngine
    from runtime import RuntimeConfig, ServingRuntime

    eng = PagedEngine(model, num_blocks=2048, block_size=16, max_rows=16)
    if True:
        eng.capture()
    cfg = RuntimeConfig(num_blocks=2048, block_size=16, max_running=16,
                        prefix_cache=prefix_cache, default_max_new=32,
                        max_prefill_tokens=1024,
                        eos_token=getattr(eng.tokenizer, "eos_token_id", None))
    rt = ServingRuntime(eng, cfg)

    shared = list(range(1000, 1000 + plen))          # 与 run_bench --shared-prefix 一致
    hand = []
    for k in range(n_req):
        own = [5000 + 17 * k + i for i in range(16)]  # 每条自己的小尾巴，保证块边界分明
        hand.append(rt.submit(shared + own, max_new=32))

    decode_ms, prefill_ms, rows = [], [], []
    guard = 0
    while not all(h.done for h in hand) and guard < 20000:
        guard += 1
        t0 = time.perf_counter()
        did = rt.step_once()
        dt = (time.perf_counter() - t0) * 1000
        if not did:
            time.sleep(0.001)
            continue
        last = getattr(rt, "last_plan", None)
        n_pref = len(getattr(last, "prefills", []) or [])
        n_dec = len(getattr(last, "decodes", []) or [])
        if n_pref:
            prefill_ms.append(dt)
        else:
            decode_ms.append(dt)
        rows.append((dt, n_pref, n_dec))

    hits = [getattr(rt._reqs[h.rid], "prefix_hit", -1) for h in hand]
    total = sum(decode_ms) + sum(prefill_ms)
    print(f"=== prefix_cache={prefix_cache} · {n_req} 条 × 共享前缀 {plen} ===")
    print(f"  prefix_hit: {hits}")
    print(f"  累计命中 {rt.sched.n_prefix_hit_tokens} token · 步数 "
          f"{len(decode_ms)}+{len(prefill_ms)} · 总 {total:.0f} ms")
    if decode_ms:
        print(f"  decode 步  中位 {statistics.median(decode_ms):6.2f} ms "
              f"（n={len(decode_ms)}）")
    if prefill_ms:
        print(f"  prefill 步 中位 {statistics.median(prefill_ms):6.2f} ms "
              f"（n={len(prefill_ms)}）")
    print(f"  生成 token {sum(len(h.tokens) for h in hand)} · "
          f"吞吐 {sum(len(h.tokens) for h in hand) / (total / 1000):.1f} tok/s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    bench(args.model, True)
    bench(args.model, False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
