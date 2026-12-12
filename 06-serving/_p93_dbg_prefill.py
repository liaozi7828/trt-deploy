"""离线复现：104 条请求（40×128 + 64×2048）在 chunk=0 下，调度器每步到底切多少。

只跑调度器 + 假引擎，不碰 GPU。目的是搞清 `_p92` 里"prefill 只喂了 1120 token"
到底是调度切错了、还是引擎/记账错了。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from blocks import BlockAllocator
from scheduler import Request, Scheduler


class FakeEngine:
    max_rows = 16

    def __init__(self):
        self.pf_calls = 0
        self.pf_rows = 0
        self.pf_tokens = 0
        self.dc_calls = 0

    def prefill(self, rid, chunk, start, blocks):
        self.pf_calls += 1
        self.pf_rows += 1
        self.pf_tokens += len(chunk)
        return 100

    def prefill_rows(self, rids, chunks, starts, blocks_list):
        self.pf_calls += 1
        self.pf_rows += len(rids)
        self.pf_tokens += sum(len(c) for c in chunks)
        return {r: 100 for r in rids}

    def decode(self, rids, positions, num_computed, blocks_list):
        self.dc_calls += 1
        return {r: 100 for r in rids}

    def adopt_prefix(self, rid, tokens):
        pass


def build(n_short: int, n_long: int):
    reqs = []
    for i in range(n_short):
        off = 100000 + i * 165
        reqs.append(Request(rid=i, prompt=list(range(off, off + 128)), max_new=64))
    for i in range(n_long):
        off = 5000 + i * 2085
        reqs.append(Request(rid=n_short + i, prompt=list(range(off, off + 2048)),
                            max_new=16))
    return reqs


def run(chunk: int, n_short: int = 40, n_long: int = 64) -> None:
    bs = 16
    reqs = build(n_short, n_long)
    per_req = max(-(-(len(r.prompt) + r.max_new) // bs) for r in reqs)
    alloc = BlockAllocator(per_req * len(reqs) + 256, bs)
    eng = FakeEngine()
    sched = Scheduler(alloc, max_running=len(reqs), max_waiting=len(reqs),
                      max_prefill_tokens=1024, max_prefill_batch=16,
                      prefill_chunk=chunk, max_model_len=4096,
                      prefix_cache=True, admit_mode="continuous")
    for r in reqs:
        sched.submit(r, now=0.0)

    orig_match = alloc.match_prefix

    def match_spy(tokens):
        hit, blks = orig_match(tokens)
        if hit:
            print(f"    [match] len(tokens)={len(tokens)} 首 4 个={tokens[:4]} → {hit}")
        return hit, blks

    alloc.match_prefix = match_spy

    for step in range(600):
        plan = sched.step(eng, now=step * 0.001)
        if plan.prefills and step < 5:
            print(f"  step {step}: prefill {len(plan.prefills)} 行 / "
                  f"{sum(e - s for _, s, e in plan.prefills)} tok, "
                  f"running {len(sched.running)} waiting {len(sched.waiting)}")
        if step == 0:
            print("    step0 事件（前 6 条）：", sched._events[:6])
            for r in sched.running[:3] + sched.running[8:10] + sched.running[-2:]:
                print(f"    rid {r.rid}: len(prompt) {len(r.prompt)} "
                      f"num_computed {r.num_computed} hit {r.prefix_hit} "
                      f"blocks {len(r.blocks)}")
        if step == 1:
            adopt = [e for e in sched._events if "补命中" in e]
            print(f"    step1 事件里补命中 {len(adopt)} 条，示例 {adopt[:2]}")
            r = sched.running[8]
            print(f"    rid {r.rid}: len {len(r.prompt)} num_computed {r.num_computed} "
                  f"hit {r.prefix_hit}")
            from blocks import _SEED, _chain
            print(f"    缓存条目数 {len(alloc.cache)}")
            hh = _SEED
            for i in range(8):
                hh = _chain(hh, r.prompt[i * 16:(i + 1) * 16])
                print(f"      块{i} hash in cache: {hh in alloc.cache} "
                      f"→ {alloc.cache.get(hh)}")
        if not sched.running and not sched.waiting:
            break
    print(f"chunk {chunk:>4}: prefill {eng.pf_calls} 次 / {eng.pf_rows} 行 / "
          f"{eng.pf_tokens} tok, decode {eng.dc_calls} 次, "
          f"步数 {sched.n_steps}, 完成 {len(sched.finished)}, 失败 {len(sched.failed)}")
    if sched.failed:
        print("  失败原因示例：", sched.failed[0].fail_reason)


def main() -> int:
    for c in (0, 64, 128):
        run(c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
