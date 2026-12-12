"""顺着运行时再追一层：同一批请求跑两遍，逐步打印 plan，看差异从哪一步开始。

`_p4_det.py` 已经证明引擎单次 prefill / 单次 decode 都是确定的（20/20 同 token），
但走 `ServingRuntime` 连跑两遍时 token 全不同。所以差异只可能来自：
  · 每步进了几个 prefill / 几个 decode（步结构不同 → 形状不同）
  · 块表不同（分配器状态跨运行不同）
  · 请求本身被改过（prompt 被追加之类）

这个脚本把三样都打出来：每步 `(prefills, decodes)` 元组、每条的块表、每条的 token。
"""

from __future__ import annotations

import argparse
import time


def trace(eng, items, *, max_new: int, tag: str) -> tuple[list[list[int]], list[tuple[int, int]]]:
    from runtime import RuntimeConfig, ServingRuntime

    cfg = RuntimeConfig(num_blocks=512, block_size=16, max_running=16,
                        max_prefill_tokens=1024, prefix_cache=False,
                        admit_mode="wave", default_max_new=max_new)
    rt = ServingRuntime(eng, cfg)
    handles = [rt.submit(list(it.prompt_ids), max_new=max_new) for it in items]
    shape: list[tuple[int, int]] = []
    while any(not h.done for h in handles):
        rt.step_once()
        plan = rt.last_plan
        if plan is None:
            time.sleep(0.0005)
            continue
        shape.append((len(plan.prefills), len(plan.decodes)))
    toks = [list(h.tokens) for h in handles]
    print(f"{tag}: 步数 {len(shape)}，形状序列（前 8 步）{shape[:8]}")
    print(f"{tag}: 每条首 4 token {[t[:4] for t in toks]}")
    blocks = [r.blocks for r in rt.sched.running] if hasattr(rt.sched, "running") else []
    print(f"{tag}: 结束时 running 块表 {blocks[:4]}")
    return toks, shape


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    import workload
    from engine import PagedEngine

    eng = PagedEngine(args.model, num_blocks=512, block_size=16, max_rows=16)
    ids = eng.tokenizer("请用一句话介绍你自己。")["input_ids"]
    spec = workload.WorkloadSpec(
        n_requests=8, qps=0.0,
        prompt=workload.LengthDist(median=64, sigma=0.0, lo=64, hi=64),
        output=workload.LengthDist(median=32, sigma=0.0, lo=32, hi=32),
        seed=11)
    items = workload.generate(spec, 32000)
    for it in items:
        it.prompt_ids[:8] = ids[:8]

    print("== 单条请求跑三遍")
    for r in range(3):
        t, _ = trace(eng, items[:1], max_new=8, tag=f"单条 #{r}")
        print(f"    tokens={t[0]}")
    print("== 八条请求跑两遍")
    a, sa = trace(eng, items, max_new=16, tag="八条 #1")
    b, sb = trace(eng, items, max_new=16, tag="八条 #2")
    print(f"== 形状序列相同：{sa == sb}")
    print(f"== 逐 token 相同：{[x == y for x, y in zip(a, b)]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
