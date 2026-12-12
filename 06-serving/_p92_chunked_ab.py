"""chunked prefill 的 A/B：在同一次运行里、用最高优化版本，比较"平分预算"与"不平分"。

之前 §0.4 里 chunked(128) 是 −16.8%，但那次的负载是 **48 条短请求**：每步的
prefill 一共才几百个 token，切片只多付了固定开销。用户的疑问是：在大 batch、
长请求的负载下，切片也许能把"一步只喂一条 1024 token"变成"16 行 × 64 token"，
既摊薄权重、又让每步更短（decode 更频繁、ITL 更低）。

两种切法干的总工作量完全一样，只是每步喂进去的**形状**不同：

  prefill_chunk = 0   老行为：排前面的请求把预算吃满 → 长 prompt 一步 1 行 1024 token
  prefill_chunk = 64  公平切片：每条吃 64 → 预算 1024 正好凑 16 行一次 prefill_rows

两个场景（都在同一进程、同一引擎、同一批张量）：

  mixed  40 条短请求（prompt 128 / out 64）+ 40 条长请求（prompt 2048 / out 8）
         同时提交。短请求很快开始 decode，长请求的 prefill 风暴会和它们抢步 ——
         这正是"chunked 降低 decode 阶段延迟"该出现的地方，看短请求的 ITL。
  long   64 条长请求（prompt 2048 / out 16）全部同时到达，只看吞吐与 TTFT。

每轮交替 arm 顺序、逐轮配对相除、取中位；每轮前用 2048³ matmul 标定当前算力
（这台机时钟 457–1560 MHz 乱跳，绝对值不可跨时段比）。

用法：
    bash run.sh p6 _p92_chunked_ab.py --model "$M" --scenario mixed --rounds 2
    bash run.sh p6 _p92_chunked_ab.py --model "$M" --scenario long  --rounds 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _p22_limit import parse_ints, pct  # noqa: E402
from _p23_scale import calibrate, parse_sizes_wide      # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "data"


def build_distinct(n: int, prompt_len: int, output_len: int, shared: int,
                   base: int) -> list[tuple[list[int], int]]:
    """n 条互不重叠的 prompt（前 `shared` 个 token 相同）。

    不能直接用 `_p22_limit.build_items`：它按 `5000 + i*100 + j` 生成，邻接请求
    之间会意外共享 ~1.9k 个 token，前缀缓存一命中 prefill 就没了 —— 实测整段
    0.9 s 跑完、只有 7 次 prefill，chunked 与不 chunked 根本拉不开差距（那是
    缓存的效果，不是切片的效果）。这里每条间隔 `prompt_len + 37`，块也不对齐。
    """
    shared = max(0, min(shared, prompt_len - 1))
    items = []
    for i in range(n):
        prompt = list(range(1000, 1000 + shared))
        off = base + i * (prompt_len + 37)
        prompt += [off + j for j in range(prompt_len - shared)]
        items.append((prompt, output_len))
    return items


def make_items(scenario: str, args) -> tuple[list, int]:
    """返回 [(prompt_ids, max_new)] 与短请求的条数（前 n_short 条是短请求）。"""
    if scenario == "long":
        items = build_distinct(args.long_n, args.prompt_len, args.output_len,
                               args.shared, 5000)
        return items, 0
    short = build_distinct(args.short_n, args.short_prompt, args.short_out, 0, 100000)
    long_ = build_distinct(args.long_n, args.prompt_len, args.output_len,
                           args.shared, 5000)
    return short + long_, len(short)


def run_arm(eng, scenario: str, chunk: int, args, budget: int | None = None) -> dict:
    from runtime import RuntimeConfig, ServingRuntime
    from _p2_sched import GpuSampler

    if budget is None:
        budget = args.prefill_tokens
    assert isinstance(budget, int), budget          # argparse 的默认值已经校验过

    items, n_short = make_items(scenario, args)
    n = len(items)
    per_req = max(-(-(len(p) + o) // args.block_size) for p, o in items)
    num_blocks = -(-(per_req * n) // 1024) * 1024 + args.num_blocks_pad

    cfg = RuntimeConfig(
        num_blocks=num_blocks, block_size=args.block_size,
        max_running=n, max_waiting=n,
        max_prefill_tokens=budget,
        max_prefill_batch=args.prefill_batch,
        prefill_chunk=chunk,
        default_max_new=args.output_len,
        max_model_len=max(args.max_model_len, args.prompt_len + args.output_len + 8),
        admit_mode="continuous",
        prefix_cache=not args.no_prefix_cache,
    )
    rt = ServingRuntime(eng, cfg)

    cnt = {"pf_calls": 0, "pf_rows": 0, "pf_tokens": 0, "pf_max_rows": 0,
           "dc_calls": 0, "dc_rows": 0}
    orig_pf, orig_pfr, orig_dc = eng.prefill, eng.prefill_rows, eng.decode

    def pf_wrap(rid, chunk_ids, start, blocks):
        cnt["pf_calls"] += 1
        cnt["pf_rows"] += 1
        cnt["pf_tokens"] += len(chunk_ids)
        cnt["pf_max_rows"] = max(cnt["pf_max_rows"], 1)
        return orig_pf(rid, chunk_ids, start, blocks)

    def pfr_wrap(rids, chunks, starts, blocks_list):
        cnt["pf_calls"] += 1
        cnt["pf_rows"] += len(rids)
        cnt["pf_tokens"] += sum(len(c) for c in chunks)
        cnt["pf_max_rows"] = max(cnt["pf_max_rows"], len(rids))
        return orig_pfr(rids, chunks, starts, blocks_list)

    def dc_wrap(rids, positions, num_computed, blocks_list):
        cnt["dc_calls"] += 1
        cnt["dc_rows"] += len(rids)
        return orig_dc(rids, positions, num_computed, blocks_list)

    eng.prefill, eng.prefill_rows, eng.decode = pf_wrap, pfr_wrap, dc_wrap

    # 预热：跑两条短请求，把图 / 编译都走一遍（计时窗口外）
    warm = [rt.submit(list(range(9000, 9032)), max_new=4) for _ in range(2)]
    while any(not h.done for h in warm):
        rt.step_once()
    rt.n_steps = 0
    for k in cnt:
        cnt[k] = 0

    t_submit = time.perf_counter()
    handles = [rt.submit(p, max_new=o) for p, o in items]
    submit_ms = (time.perf_counter() - t_submit) * 1000.0

    step_ms: list[float] = []
    t0 = time.perf_counter()
    try:
        with GpuSampler() as sampler:
            while any(not h.done for h in handles):
                t1 = time.perf_counter()
                busy = rt.step_once()
                step_ms.append((time.perf_counter() - t1) * 1000.0)
                if not busy:
                    time.sleep(0.0005)
        wall = time.perf_counter() - t0
    finally:
        eng.prefill, eng.prefill_rows, eng.decode = orig_pf, orig_pfr, orig_dc

    tokens = sum(len(h.tokens) for h in handles)
    itl_all = [x for h in handles for x in h.tok_times]
    short_itl = [x for h in handles[:n_short] for x in h.tok_times]
    short_ttft = [h.ttft_ms for h in handles[:n_short] if h.t_first]
    long_ttft = [h.ttft_ms for h in handles[n_short:] if h.t_first]

    out = {
        "scenario": scenario, "prefill_chunk": chunk,
        "prefill_budget": budget, "requests": n,
        "n_short": n_short, "num_blocks": num_blocks,
        "max_running": n, "max_prefill_tokens": args.prefill_tokens,
        "max_prefill_batch": args.prefill_batch,
        "submit_ms": round(submit_ms, 1),
        "wall_s": round(wall, 3),
        "tokens": tokens,
        "tok_s": round(tokens / wall, 1),
        "steps": rt.n_steps,
        "step_ms_p50": round(pct(step_ms, 0.5), 2),
        "step_ms_p99": round(pct(step_ms, 0.99), 2),
        "gpu_util_pct": round(sampler.mean, 1),
        "pf_calls": cnt["pf_calls"], "pf_rows": cnt["pf_rows"],
        "pf_tokens": cnt["pf_tokens"], "pf_rows_max": cnt["pf_max_rows"],
        "pf_rows_per_call": round(cnt["pf_rows"] / max(1, cnt["pf_calls"]), 2),
        "dc_calls": cnt["dc_calls"], "dc_rows": cnt["dc_rows"],
        "ttft_p50_ms": round(pct([h.ttft_ms for h in handles if h.t_first], 0.5), 1),
        "ttft_p99_ms": round(pct([h.ttft_ms for h in handles if h.t_first], 0.99), 1),
        "short_ttft_p50": round(pct(short_ttft, 0.5), 1) if short_ttft else 0.0,
        "long_ttft_p50": round(pct(long_ttft, 0.5), 1) if long_ttft else 0.0,
        "itl_p50_ms": round(pct(itl_all, 0.5), 2),
        "itl_p99_ms": round(pct(itl_all, 0.99), 2),
        "short_itl_p50": round(pct(short_itl, 0.5), 2) if short_itl else 0.0,
        "short_itl_p99": round(pct(short_itl, 0.99), 2) if short_itl else 0.0,
        "short_itl_max": round(max(short_itl), 2) if short_itl else 0.0,
    }
    print(f"  chunk {chunk:>4}: {out['tok_s']:>8.1f} tok/s  wall {wall:>6.2f} s  "
          f"步 {rt.n_steps:>4} × {out['step_ms_p50']:>6.2f} ms (p99 {out['step_ms_p99']:>6.2f})  "
          f"prefill {cnt['pf_calls']:>4} 次 / 均 {out['pf_rows_per_call']:>4.2f} 行 / "
          f"max {cnt['pf_max_rows']:>2} 行  "
          f"TTFT p50 {out['ttft_p50_ms']:>7.1f}  ITL p50 {out['itl_p50_ms']:>5.2f} p99 {out['itl_p99_ms']:>6.2f}  "
          f"短ITL max {out['short_itl_max']:>6.2f}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--scenario", choices=["mixed", "long"], default="mixed")
    ap.add_argument("--chunks", default="0,64,128,256",
                    help="prefill_chunk 取值，0 = 老行为（不平分预算）")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--prompt-len", type=int, default=2048)
    ap.add_argument("--output-len", type=int, default=16)
    ap.add_argument("--long-n", type=int, default=64)
    ap.add_argument("--shared", type=int, default=0)
    ap.add_argument("--short-n", type=int, default=40)
    ap.add_argument("--short-prompt", type=int, default=128)
    ap.add_argument("--short-out", type=int, default=64)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--prefill-tokens", type=int, default=1024)
    ap.add_argument("--budgets", default="",
                    help="每步 prefill 预算的取值（逗号分隔），给了就扫预算 × chunk")
    ap.add_argument("--prefill-batch", type=int, default=16)
    ap.add_argument("--num-blocks-pad", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--graph-step-high", type=int, default=32)
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--tag", default="chunked")
    args = ap.parse_args()

    chunks = parse_ints(args.chunks)
    max_rows = (args.long_n + (0 if args.scenario == "long" else args.short_n))
    per_req = -(-(args.prompt_len + args.output_len) // args.block_size)
    num_blocks = -(-(per_req * max_rows) // 1024) * 1024 + args.num_blocks_pad

    import torch
    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.cache_size_limit = 64

    from engine import PagedEngine

    sizes = parse_sizes_wide(max_rows, args.graph_step_high)
    print(f"场景 {args.scenario}  {max_rows} 行  {num_blocks} 块  "
          f"图 {len(sizes)} 张  prefill 预算 {args.prefill_tokens} / 批量 {args.prefill_batch}")
    t_build = time.perf_counter()
    eng = PagedEngine(args.model, num_blocks=num_blocks,
                      block_size=args.block_size, max_rows=max_rows)
    eng.enable_compile_decode()
    eng.capture(tuple(sizes))
    print(f"建引擎 + 捕图 {time.perf_counter() - t_build:.1f} s")

    # arm = (每步 prefill 预算, 每条最多喂多少)。chunk=0 时"排第一的请求吃满预算"。
    # 真正决定"一步里 prefill 占多久"的是**预算**，chunk 只决定这一步切成几行：
    #   预算 1024 + chunk 0   → 长 prompt 一步 1 行 1024 token（步最重）
    #   预算 256  + chunk 64  → 4 行 × 64 token（步最轻）
    # 所以延迟那半张表必须扫预算，否则两个 arm 每步都是 1024 token，当然量不出差别。
    budgets = parse_ints(args.budgets) if args.budgets else [args.prefill_tokens]
    arms = [(b, c) for b in budgets for c in chunks]
    keys = [f"b{b}c{c}" for b, c in arms]

    results: dict[str, list[dict]] = {k: [] for k in keys}
    for rd in range(args.rounds):
        order = list(range(len(arms))) if rd % 2 == 0 else list(reversed(range(len(arms))))
        print(f"— 第 {rd + 1} 轮  顺序 {[keys[i] for i in order]}")
        for i in order:
            b, c = arms[i]
            cal = calibrate(reps=2)
            r = run_arm(eng, args.scenario, c, args, budget=b)
            r["round"] = rd
            r["cal_tflops"] = round(cal, 2)
            results[keys[i]].append(r)

    out = {"scenario": args.scenario, "chunks": chunks, "budgets": budgets,
           "rounds": args.rounds,
           "config": {k: v for k, v in vars(args).items() if k != "model"},
           "arms": results}

    # 逐轮配对：同一轮里各 arm 相对 base(=第一个 arm) 的比值，取中位
    base = keys[0]
    ratios: dict[str, float] = {}
    for k in keys[1:]:
        rs = [r["tok_s"] / b["tok_s"] for r, b in zip(results[k], results[base])]
        ratios[k] = round(pct(rs, 0.5), 3)
    out["ratio_vs_base"] = ratios
    out["base"] = base

    print("\n汇总（同进程、逐轮配对取中位）：")
    for k in keys:
        vals = [r["tok_s"] for r in results[k]]
        print(f"  {k:>9}: tok/s 中位 {pct(vals, 0.5):>8.1f}  "
              f"步 {pct([r['steps'] for r in results[k]], 0.5):>6.1f}  "
              f"步长 {pct([r['step_ms_p50'] for r in results[k]], 0.5):>6.2f} ms  "
              f"ITL p50 {pct([r['itl_p50_ms'] for r in results[k]], 0.5):>6.2f} ms  "
              f"TTFT p50 {pct([r['ttft_p50_ms'] for r in results[k]], 0.5):>7.1f} ms  "
              f"prefill 均 {pct([r['pf_rows_per_call'] for r in results[k]], 0.5):>5.2f} 行")
    for k, v in ratios.items():
        print(f"  {k} / {base} = {v:.3f}×")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{args.tag}_{args.scenario}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写到 {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
