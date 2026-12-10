"""核对：图路径与 eager 路径的 greedy token 到底一致到什么程度。

`_p2_sched.py` 的五级对照里，每一级的输出指纹都不一样（连 L1 = 只加图 都不同），
这要么是 bug，要么是"同一行在不同 pad 形状下最后几位不同、argmax 偶尔翻转"。
这个脚本把两种可能分开：

  A  eager 跑两遍                → 验"同一路径是否确定"
  B  只捕获 16 行一张图（pad 与 eager 相同）→ 验"同形状下图与 eager 是否逐位一致"
  C  多尺寸图（pad 随批量变）     → 验"换 pad 形状会不会改变 token"

判据：B 必须与 A 相同（否则是图的 bug）；C 允许不同，但要数清差多少条。

用法：
    python _p3_bitexact.py --model ~/.cache/.../snapshots/<hash>
"""

from __future__ import annotations

import argparse
import time

import torch

REQS = 8
PROMPT = 64
OUT = 32


def run(eng, items, *, fresh: bool = True) -> list[list[int]]:
    from runtime import RuntimeConfig, ServingRuntime

    cfg = RuntimeConfig(num_blocks=512, block_size=16, max_running=16,
                        max_prefill_tokens=1024, prefix_cache=False,
                        admit_mode="wave", default_max_new=OUT)
    rt = ServingRuntime(eng, cfg)
    handles = [rt.submit(list(it.prompt_ids), max_new=OUT) for it in items]
    while any(not h.done for h in handles):
        if not rt.step_once():
            time.sleep(0.0005)
    return [list(h.tokens) for h in handles]


def compare(tag: str, a: list[list[int]], b: list[list[int]]) -> int:
    diff = [i for i in range(len(a)) if a[i] != b[i]]
    same = sum(1 for i in range(len(a)) for x, y in zip(a[i], b[i]) if x == y)
    total = sum(len(a[i]) for i in range(len(a)))
    print(f"  {tag}: {len(a) - len(diff)}/{len(a)} 条完全一致；"
          f"token 级相同 {same}/{total} = {same / total:.1%}"
          + ("" if not diff else f"；不同的是请求 {diff}"))
    for i in diff[:2]:
        head = next(k for k in range(min(len(a[i]), len(b[i]))) if a[i][k] != b[i][k])
        print(f"    请求 {i} 第 {head} 个 token 起分叉：\n      A {a[i][max(0, head - 2):head + 6]}"
              f"\n      B {b[i][max(0, head - 2):head + 6]}")
    return len(diff)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    import workload
    from engine import PagedEngine

    eng = PagedEngine(args.model, num_blocks=512, block_size=16, max_rows=16)
    ids = eng.tokenizer("请用一句话介绍你自己。")["input_ids"]
    items = workload.generate(workload.WorkloadSpec(
        n_requests=REQS, qps=0.0,
        prompt=workload.LengthDist(median=PROMPT, sigma=0.0, lo=PROMPT, hi=PROMPT),
        output=workload.LengthDist(median=OUT, sigma=0.0, lo=OUT, hi=OUT),
        seed=11), 32000)
    for it in items:
        it.prompt_ids[:8] = ids[:8]

    print("== A. eager 三遍（确定性）")
    a1 = run(eng, items)
    a2 = run(eng, items)
    a3 = run(eng, items)
    compare("eager #1 vs #2", a1, a2)
    compare("eager #1 vs #3", a1, a3)

    print("== B. 只捕获 16 行一张图（pad 与 eager 同为 16）")
    eng.capture(sizes=(16,))
    b = run(eng, items)
    compare("eager vs 单图(16)", a1, b)
    del eng
    torch.cuda.empty_cache()

    print("== C. 多尺寸图（pad 随批量变）")
    eng2 = PagedEngine(args.model, num_blocks=512, block_size=16, max_rows=16)
    eng2.capture()
    c = run(eng2, items)
    compare("eager vs 多尺寸", a1, c)
    compare("单图(16) vs 多尺寸", b, c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
