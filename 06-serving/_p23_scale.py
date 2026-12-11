"""往"算力或带宽受限"那一头推：在 256 并发之上继续加行数，看能到哪。

背景（`_p22_limit.py`）：全开之后 256 并发 9640.9 / 9820.4 tok/s，一步 21.7 ms，
折算 11.7 TFLOP/s（峰值 26）与 43 GB/s（拷贝上限 300+）。两个读数都离上限很远，
但行数从 96 加到 256 时**每行成本基本不变**（96 行 10.90 ms、256 行 21.71 ms），
说明瓶颈是"每步几百个小 kernel 的固定延迟"，不是喂不饱。

这个脚本就回答一件事：继续加行数，TFLOP/s 与 GB/s 会不会真的抬起来？还是会先撞
到别的墙（队列上限、块预算、显存、编译时间）。

三个必须跟着放开的开关：

1. `RuntimeConfig.max_waiting` 默认 256 —— 超过就 `scheduler.Rejected: 队列已满`。
2. 块预算：每条请求 ceil((prompt+output)/block_size) 块，行数翻倍块数也翻倍。
3. 图粒度：高位不能每 16 行一张（那是 60 多张图、几十次编译），改成 256 以上每
   `--graph-step-high` 行一张，配合"白算 ≤ 一步的 1/8"。

用法：
    bash run.sh p6 _p23_scale.py --model ... --rows-list 320,384,512
    bash run.sh p6 _p23_scale.py --model ... --rows-list 512,768,1024 --graph-step-high 64
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _p22_limit import build_items, parse_ints, pct  # noqa: E402  同一条负载

OUT_DIR = Path(__file__).resolve().parent / "data"
FLOP_PER_TOKEN = 2.0 * 0.494e9      # 权重 494M 参数，每 token 两次乘加
WEIGHT_BYTES = 942e6                # fp16 权重每次解码都要过一遍


def parse_sizes_wide(rows: int, step_high: int = 32) -> list[int]:
    """1,2,4,…,64，然后到 256 每 16 行，再往上每 `step_high` 行，最后补 rows。"""
    out, s = [], 1
    while s <= min(64, rows):
        out.append(s)
        s *= 2
    x = (out[-1] if out else 0) + 16
    while x <= min(256, rows):
        out.append(x)
        x += 16
    x = (out[-1] if out else 0)
    while x + step_high <= rows:
        x += step_high
        out.append(x)
    if rows not in out:
        out.append(rows)
    return sorted(set(out))


def calibrate(reps: int = 3, size: int = 2048) -> float:
    """量一下**此刻**这个 GPU 能跑多少 TFLOP/s。

    为什么非做不可：这台是 5060 笔记本，负载下时钟在 457 / 682 / 990 / 1560 MHz
    之间来回跳（`_p24_clocks.py` 实测，100% util、114 W 也照样跳），同一个脚本
    隔十分钟跑出来的绝对值能差 4 倍。拿"当前算力 ÷ 最好算力"当归一化系数，
    比在不同时钟下直接比 tok/s 诚实得多。
    """
    import torch
    a = torch.randn(size, size, dtype=torch.float16, device="cuda")
    b = torch.randn(size, size, dtype=torch.float16, device="cuda")
    best = 0.0
    for _ in range(reps):
        for _ in range(2):                 # 预热，让时钟先起来一点
            a @ b
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n = 8
        for _ in range(n):
            a @ b
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        best = max(best, 2.0 * size ** 3 * n / dt / 1e12)
    del a, b
    torch.cuda.empty_cache()
    return best


def run_one(eng, args, rows: int, RuntimeConfig, ServingRuntime, GpuSampler,
            cal: float = 0.0, cal_best: float = 0.0) -> dict:
    # max_model_len 默认 4096（runtime.py），长上下文实验要通过 --max-model-len 显式放开，
    # 否则 submit 会报 "prompt 8192 + max_new 32 > max_model_len 4096"。
    cfg = RuntimeConfig(num_blocks=args.num_blocks, block_size=args.block_size,
                        max_running=rows, max_waiting=rows,
                        max_prefill_tokens=args.prefill_tokens,
                        max_prefill_batch=args.prefill_batch,
                        default_max_new=args.output_len,
                        max_model_len=getattr(args, "max_model_len", 4096),
                        admit_mode="continuous",
                        prefix_cache=not args.no_prefix_cache)
    rt = ServingRuntime(eng, cfg)

    # 数一下这一步里到底喂了多少 token：prefill 与 decode 的 FLOPs 差一个量级，
    # 只按 decode 估会漏掉一半工作量（见这个文件末尾的说明）。
    cnt = {"prefill_rows": 0, "prefill_tokens": 0, "decode_rows": 0}
    orig_pf, orig_dc = eng.prefill_rows, eng.decode

    def pf_wrap(*a, **kw):
        rids = kw.get("rids", a[0] if a else [])
        chunks = kw.get("chunks", a[1] if len(a) > 1 else [])
        cnt["prefill_rows"] += len(rids)
        cnt["prefill_tokens"] += sum(len(c) for c in chunks)
        return orig_pf(*a, **kw)

    def dc_wrap(*a, **kw):
        rids = kw.get("rids", a[0] if a else [])
        cnt["decode_rows"] += len(rids)
        return orig_dc(*a, **kw)

    eng.prefill_rows, eng.decode = pf_wrap, dc_wrap
    try:
        warm = [rt.submit(list(range(9000, 9032)), max_new=4) for _ in range(2)]
        while any(not h.done for h in warm):
            rt.step_once()
    finally:
        eng.prefill_rows, eng.decode = orig_pf, orig_dc
    rt.n_steps = 0
    for k in cnt:
        cnt[k] = 0

    items = build_items(rows, args.prompt_len, args.output_len, args.shared)
    t_submit = time.perf_counter()
    handles = [rt.submit(p, max_new=o) for p, o in items]
    submit_ms = (time.perf_counter() - t_submit) * 1000.0

    eng.prefill_rows, eng.decode = pf_wrap, dc_wrap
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
        eng.prefill_rows, eng.decode = orig_pf, orig_dc

    tokens = sum(len(h.tokens) for h in handles)
    steps = rt.n_steps
    per_step = tokens / max(1, steps)
    med = pct(step_ms, 0.5)
    # 一步里真正在算的是 decode 步：行数 × 每行一个 token
    flops = per_step * FLOP_PER_TOKEN
    tflops = flops / (med * 1e-3) / 1e12 if med else 0.0
    gbs = WEIGHT_BYTES / (med * 1e-3) / 1e9 if med else 0.0
    # 整体账：prefill 每个 token 走一遍权重（2×N），decode 还多一次 LM head
    total_tflop = (cnt["prefill_tokens"] * 2 * args.n_body
                   + cnt["decode_rows"] * 2 * (args.n_body + args.n_head)) / 1e12
    achieved = total_tflop / wall if wall else 0.0
    out = {
        "rows": rows, "requests": rows,
        "prompt_len": args.prompt_len, "output_len": args.output_len,
        "shared_tokens": args.shared,
        "num_blocks": args.num_blocks,
        "max_waiting": rows,
        "prefill_batch": args.prefill_batch,
        "prefill_tokens_budget": args.prefill_tokens,
        "prefill_rows": cnt["prefill_rows"],
        "prefill_tokens": cnt["prefill_tokens"],
        "decode_rows": cnt["decode_rows"],
        "submit_ms": round(submit_ms, 1),
        "wall_s": round(wall, 3),
        "tokens": tokens,
        "tok_s": round(tokens / wall, 1),
        "tok_per_step": round(per_step, 1),
        "steps": steps,
        "gpu_util_pct": round(sampler.mean, 1),
        "step_ms_median": round(med, 2),
        "step_ms_p10": round(pct(step_ms, 0.1), 2),
        "step_ms_p90": round(pct(step_ms, 0.9), 2),
        "ttft_p50_ms": round(pct([h.ttft_ms for h in handles if h.t_first], 0.5), 1),
        "ttft_p99_ms": round(pct([h.ttft_ms for h in handles if h.t_first], 0.99), 1),
        "itl_effective_ms": round(wall * 1000.0 / max(1, args.output_len), 2),
        "decode_tflops": round(tflops, 2),
        "gb_per_s": round(gbs, 1),
        "total_tflop": round(total_tflop, 1),
        "achieved_tflops": round(achieved, 2),
        "peak_pct": round(100.0 * achieved / args.peak, 1),
        # 归一化：把"此刻的算力"折算回这台机最好时的算力（见 calibrate 的注释）
        "cal_tflops": round(cal, 2),
        "cal_best": round(cal_best, 2),
        "clock_factor": round(cal_best / cal, 3) if cal else 0.0,
        "tok_s_norm": round(tokens / wall * (cal_best / cal), 1) if cal else 0.0,
    }
    print(f"rows {rows:>4}: {out['tok_s']:>8.1f} tok/s  util {out['gpu_util_pct']:>4.1f}%  "
          f"一步 {med:>6.2f} ms  {per_step:>6.1f} tok/步  "
          f"总量 {total_tflop:>6.1f} TFLOP / {wall:.2f} s = {achieved:>5.2f} TFLOP/s "
          f"({out['peak_pct']:>4.1f}% of {args.peak})  "
          f"算力 {cal:.1f}/{cal_best:.1f} → 归一 {out['tok_s_norm']:>7.1f} tok/s  "
          f"prefill {cnt['prefill_tokens']:>6} tok  "
          f"TTFT p50 {out['ttft_p50_ms']} ms")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows-list", required=True, help="逗号分隔，例如 320,384,512")
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--shared", type=int, default=192)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--num-blocks", type=int, default=0,
                    help="0 = 按 max_rows 自动算（每请求 ceil((prompt+output)/bs) 块）")
    ap.add_argument("--graph-step-high", type=int, default=32)
    ap.add_argument("--prefill-batch", type=int, default=16,
                    help="一次 prefill 前向最多合几行（scheduler.max_prefill_batch）")
    ap.add_argument("--prefill-tokens", type=int, default=4096,
                    help="一步最多喂多少 prefill token（scheduler.max_prefill_tokens）")
    ap.add_argument("--peak", type=float, default=33.7,
                    help="实测 fp16 峰值 TFLOP/s（roofline 脚本 best-of 2048/4096）")
    ap.add_argument("--rounds", type=int, default=2,
                    help="每档跑几遍（交替顺序，取中位；这台机会降频，至少 2 遍）")
    ap.add_argument("--no-calibrate", dest="calibrate", action="store_false",
                    help="跳过「当前算力」归一化（不建议）")
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--tag", default="scale")
    args = ap.parse_args()

    rows_list = parse_ints(args.rows_list)
    args.max_rows = max(rows_list)
    per_req = -(-(args.prompt_len + args.output_len) // args.block_size)
    if args.num_blocks <= 0:
        args.num_blocks = -(-(per_req * args.max_rows) // 1024) * 1024

    import torch
    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.cache_size_limit = 64

    from engine import PagedEngine
    from runtime import RuntimeConfig, ServingRuntime
    from _p2_sched import GpuSampler

    sizes = parse_sizes_wide(args.max_rows, args.graph_step_high)
    print(f"rows {rows_list}  num_blocks {args.num_blocks}  图 {len(sizes)} 张：{sizes[:8]}…{sizes[-4:]}")
    t_build = time.perf_counter()
    eng = PagedEngine(args.model, num_blocks=args.num_blocks,
                      block_size=args.block_size, max_rows=args.max_rows)
    eng.enable_compile_decode()
    eng.capture(sizes)
    build_s = time.perf_counter() - t_build
    print(f"建 {build_s:.1f} s，{len(eng._graphs)} 张图")

    # 每 token 的乘加次数直接按结构算：24 层 × (4h² + 3h·ff)，LM head 另算
    mcfg = eng.model.config
    h, ff, n_layers = mcfg.hidden_size, mcfg.intermediate_size, mcfg.num_hidden_layers
    args.n_body = n_layers * (4 * h * h + 3 * h * ff)
    args.n_head = mcfg.vocab_size * h
    print(f"结构账：每 token 主体 {args.n_body/1e6:.0f}M 参数（{2*args.n_body/1e9:.3f} GFLOP），"
          f"head {args.n_head/1e6:.0f}M（{2*args.n_head/1e9:.3f} GFLOP）")

    results = []
    cal_best = 0.0
    passes = {r: [] for r in rows_list}
    for _round in range(args.rounds):
        order = rows_list if _round % 2 == 0 else list(reversed(rows_list))
        for rows in order:
            cal0 = calibrate() if args.calibrate else 0.0
            cal_best = max(cal_best, cal0)
            try:
                r = run_one(eng, args, rows, RuntimeConfig, ServingRuntime, GpuSampler,
                            cal=cal0, cal_best=cal_best)
            except Exception as exc:                       # noqa: BLE001
                print(f"rows {rows}: 失败 {type(exc).__name__}: {exc}")
                results.append({"rows": rows, "error": f"{type(exc).__name__}: {exc}"})
                continue
            cal1 = calibrate() if args.calibrate else 0.0
            cal_best = max(cal_best, cal1)
            r["build_s"] = round(build_s, 1)
            r["round"] = _round
            passes[rows].append(r)
            results.append(r)
            # 每跑完一档存一次盘，崩在后面的档也不丢前面的数
            trail = OUT_DIR / f"scale_{args.tag}.json"
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            trail.write_text(json.dumps({"build_s": round(build_s, 1),
                                         "prompt_len": args.prompt_len,
                                         "output_len": args.output_len,
                                         "shared_tokens": args.shared,
                                         "num_blocks": args.num_blocks,
                                         "max_rows": args.max_rows,
                                         "prefill_batch": args.prefill_batch,
                                         "prefill_tokens": args.prefill_tokens,
                                         "graph_sizes": sizes,
                                         "results": results},
                                        indent=2, ensure_ascii=False), encoding="utf-8")

    ok = [r for r in results if "tok_s" in r]
    if ok:
        print("\n== 每档取中位 ==")
        summary = []
        for rows, rs in passes.items():
            if not rs:
                continue
            med = pct([r["tok_s"] for r in rs], 0.5)
            med_n = pct([r["tok_s_norm"] for r in rs], 0.5)
            achieved = pct([r["achieved_tflops"] for r in rs], 0.5)
            pct_peak = pct([r["peak_pct"] for r in rs], 0.5)
            one = pct([r["step_ms_median"] for r in rs], 0.5)
            print(f"  rows {rows:>4}: {med:>8.1f} tok/s（归一 {med_n:>8.1f}）  "
                  f"一步 {one:>6.2f} ms  {achieved:>5.2f} TFLOP/s（{pct_peak:>4.1f}%）")
            summary.append({"rows": rows, "tok_s_median": round(med, 1),
                            "tok_s_norm_median": round(med_n, 1),
                            "achieved_tflops_median": round(achieved, 2),
                            "peak_pct_median": round(pct_peak, 1),
                            "step_ms_median": round(one, 2),
                            "rounds": len(rs)})
        best = max(summary, key=lambda r: r["tok_s_norm_median"])
        print(f"归一后最高 {best['tok_s_norm_median']} tok/s @ rows {best['rows']}，"
              f"整体 {best['achieved_tflops_median']} TFLOP/s（{best['peak_pct_median']}% of {args.peak}）")
        trail = OUT_DIR / f"scale_{args.tag}.json"
        payload = json.loads(trail.read_text(encoding="utf-8"))
        payload["summary"] = summary
        payload["cal_best"] = round(cal_best, 2)
        trail.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"结果写入 {OUT_DIR / f'scale_{args.tag}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
