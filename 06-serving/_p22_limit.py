"""极限吞吐测试：拿**全部优化都开着**的那一版，只改同时跑多少条。

和 `_p16` / `_p19` 的区别：那两个是"逐级证明每一步值多少"（一次只改一个变量）；
这个脚本只回答"这一版最快能跑多快"，所以固定的是**最终形态**：

  compile(decode) + 多尺寸 CUDA Graph + 批量 prefill + 一次 H2D + 迟到的前缀命中

两件必须做的事：

1. `torch._dynamo.config.recompile_limit` 默认 8，而 decode 编一次管一种行数，
   8 种形状就撞上限 → 后面的形状悄悄退回 eager，测出来的不是"最好那版"。
2. **一个进程里扫多个并发**（`--rows-list`）：跨进程的绝对值会被时钟漂移污染
   （这台机 20% 上下），同一进程里交替跑才比得出"哪个并发更好"。

每换一个并发都新建一个 `ServingRuntime`，因此块分配器与前缀缓存都是冷的，
不会出现"上一轮已经把共享前缀算好、下一轮白捡"。

用法：
    bash run.sh p6 _p22_limit.py --model ... --rows-list 96,128,192,256
    bash run.sh p6 _p22_limit.py --model ... --rows 96 --output-len 128
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT_DIR = Path(__file__).resolve().parent / "data"


def parse_ints(text: str) -> list[int]:
    return [int(p) for p in re.split(r"[, ]+", text.strip()) if p]


def parse_sizes(rows: int, step: int = 16) -> list[int]:
    """图的行数粒度：1,2,4,…,64，之后每 `step` 行一张，直到 rows。

    为什么不用"只有 2 的幂"：`_graph_for(n)` 挑"能装下 n 行的最小图"，只有幂时
    192 行会被路由到 256 行的图 → 白算 64 行（实测 192 行只有 7911 tok/s，比
    128 行的 9331 还低，就是因为这个降级）。粒度到 16 行之后，浪费 ≤ 6%。
    """
    out = []
    s = 1
    while s <= min(64, rows):
        out.append(s)
        s *= 2
    x = (out[-1] if out else 0) + step
    while x < rows:
        out.append(x)
        x += step
    if rows not in out:
        out.append(rows)
    return out


def build_items(n: int, prompt_len: int, output_len: int, shared: int):
    """n 条请求，前 `shared` 个 token 相同，其余每个位置按请求下标偏移。"""
    shared = max(0, min(shared, prompt_len - 1))
    items = []
    for i in range(n):
        prompt = list(range(1000, 1000 + shared))
        prompt += [5000 + i * 100 + j for j in range(prompt_len - shared)]
        items.append((prompt, output_len))
    return items


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    ys = sorted(xs)
    return ys[min(len(ys) - 1, int(q * (len(ys) - 1)))]


def run_one(eng, args, rows: int, RuntimeConfig, ServingRuntime, GpuSampler) -> dict:
    cfg = RuntimeConfig(num_blocks=args.num_blocks, block_size=args.block_size,
                        max_running=rows, max_prefill_tokens=4096,
                        default_max_new=args.output_len,
                        admit_mode="continuous",
                        prefix_cache=not args.no_prefix_cache)
    rt = ServingRuntime(eng, cfg)

    # 预热：一次小请求，把缓存、page table、统计器都走一遍（时间不计）
    warm = [rt.submit(list(range(9000, 9032)), max_new=4) for _ in range(2)]
    while any(not h.done for h in warm):
        rt.step_once()
    rt.n_steps = 0

    items = build_items(rows, args.prompt_len, args.output_len, args.shared)
    t_submit = time.perf_counter()
    handles = [rt.submit(p, max_new=o) for p, o in items]
    submit_ms = (time.perf_counter() - t_submit) * 1000.0

    step_ms: list[float] = []
    t0 = time.perf_counter()
    with GpuSampler() as sampler:
        while any(not h.done for h in handles):
            t1 = time.perf_counter()
            busy = rt.step_once()
            step_ms.append((time.perf_counter() - t1) * 1000.0)
            if not busy:
                time.sleep(0.0005)
    wall = time.perf_counter() - t0

    tokens = sum(len(h.tokens) for h in handles)
    ttft = [h.ttft_ms for h in handles if h.t_first]
    steps = rt.n_steps
    out = {
        "rows": rows, "requests": rows,
        "prompt_len": args.prompt_len, "output_len": args.output_len,
        "shared_tokens": args.shared,
        "compile": not args.no_compile,
        "prefix_cache": not args.no_prefix_cache,
        "graph_sizes": parse_sizes(args.max_rows),
        "submit_ms": round(submit_ms, 1),
        "wall_s": round(wall, 3),
        "tokens": tokens,
        "tok_s": round(tokens / wall, 1),
        "tok_per_step": round(tokens / max(1, steps), 1),
        "steps": steps,
        "gpu_util_pct": round(sampler.mean, 1),
        "step_ms_median": round(pct(step_ms, 0.5), 2),
        "step_ms_p10": round(pct(step_ms, 0.1), 2),
        "step_ms_p90": round(pct(step_ms, 0.9), 2),
        "ttft_p50_ms": round(pct(ttft, 0.5), 1),
        "ttft_p99_ms": round(pct(ttft, 0.99), 1),
        # 这份负载里每个请求每步各拿一个 token，所以"每请求的 token 间隔"
        # 就是一步的时间（不要用 tok_times：运行时是批量同步的，时间戳会成簇）。
        "itl_effective_ms": round(wall * 1000.0 / max(1, args.output_len), 2),
    }
    print(f"rows {rows:>3}: {out['tok_s']:>8.1f} tok/s  wall {out['wall_s']:>5.2f} s  "
          f"util {out['gpu_util_pct']:>4.1f}%  一步 {out['step_ms_median']:>6.2f} ms  "
          f"{out['tok_per_step']:>5.1f} tok/步  步数 {steps}  "
          f"TTFT p50 {out['ttft_p50_ms']} ms  每请求 ITL≈{out['itl_effective_ms']} ms")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=96)
    ap.add_argument("--rows-list", default="",
                    help="逗号分隔：一个进程内依次跑这些并发（同一份时钟，最可比）")
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--shared", type=int, default=192)
    ap.add_argument("--num-blocks", type=int, default=8192)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    rows_list = parse_ints(args.rows_list) if args.rows_list else [args.rows]
    args.max_rows = max(rows_list)

    # 块够不够：每条请求 prompt+output 个 token，按 block_size 向上取整
    per_req = -(-(args.prompt_len + args.output_len) // args.block_size)
    need = per_req * args.max_rows
    if need > args.num_blocks:
        raise SystemExit(f"num_blocks {args.num_blocks} 不够：需要 {need}")

    import torch
    torch._dynamo.config.recompile_limit = 64       # 见 docstring
    torch._dynamo.config.cache_size_limit = 64

    from engine import PagedEngine
    from runtime import RuntimeConfig, ServingRuntime
    from _p2_sched import GpuSampler

    t_build = time.perf_counter()
    eng = PagedEngine(args.model, num_blocks=args.num_blocks,
                      block_size=args.block_size, max_rows=args.max_rows)
    if not args.no_compile:
        eng.enable_compile_decode()
    eng.capture(parse_sizes(args.max_rows))
    build_s = time.perf_counter() - t_build

    results = []
    for rows in rows_list:
        r = run_one(eng, args, rows, RuntimeConfig, ServingRuntime, GpuSampler)
        r["build_s"] = round(build_s, 1)
        results.append(r)

    tag = f"_{args.tag}" if args.tag else ""
    trail = OUT_DIR / f"limit{tag}.json"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trail.write_text(json.dumps({"build_s": round(build_s, 1),
                                 "prompt_len": args.prompt_len,
                                 "output_len": args.output_len,
                                 "shared_tokens": args.shared,
                                 "compile": not args.no_compile,
                                 "prefix_cache": not args.no_prefix_cache,
                                 "num_blocks": args.num_blocks,
                                 "max_rows": args.max_rows,
                                 "results": results},
                                indent=2, ensure_ascii=False),
                     encoding="utf-8")
    best = max(results, key=lambda r: r["tok_s"])
    print(f"最高 {best['tok_s']} tok/s @ rows {best['rows']}（建 {build_s:.1f} s）")
    print(f"结果写入 {trail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
