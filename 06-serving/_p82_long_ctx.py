"""把单条请求的上下文一路加长，看到哪一档开始撞显存（KV 池 / 激活 / 权重）。

两种模式：

* `--mode ctx`：一条一条地跑，prompt 从 512 加到 32768，量 TTFT（prefill 的墙钟）、
  稳态 ITL（每个 token 要读多长的 KV）、以及每一步的显存占用。用来回答"多长还能跑"。
* `--mode cap`：固定一个长度，同时塞到块池刚好用尽，量"这个长度最多并发几条"，
  以及撞墙时的表现（排队 / `Rejected` / 抢占）。用来回答"什么时候显存成为瓶颈"。

池子大小与长度的关系是硬的：一块 16 token、24 层、K+V、2 个 KV 头、64 维 fp16
= 16*2*64*2*2*24 = 196608 B ≈ 192 KiB。所以

    总 KV 容量（token）= num_blocks * 16
    一条 L token 的请求 ≈ ceil(L/16) 块 ≈ L/16 * 192 KiB

用法：
    python _p82_long_ctx.py --model $M --mode ctx
    python _p82_long_ctx.py --model $M --mode cap --length 4096
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "data"

GiB = 1024.0 ** 3


def build(model: str, args):
    from engine import PagedEngine

    eng = PagedEngine(model, num_blocks=args.num_blocks, block_size=args.block_size,
                      max_rows=args.max_rows, kv_dtype=args.kv_dtype)
    if args.kv_dtype == "int8":
        # int8 KV 必须先用一段真实文本标定每头每通道的 scale（见 engine.calibrate）。
        # 标定会在内部临时建一个 fp16 池，结束再切回 int8。
        import calib_text
        ids = eng.tokenizer(calib_text.CALIB_LONG)["input_ids"][:args.calib_tokens]
        eng.calibrate(ids)
        print(f"[int8] 标定 {len(ids)} token，granularity={eng.quant.granularity}", flush=True)
    if args.skip_graph:
        return eng, 0.0
    sizes = tuple(sorted({s for s in (1, 2, 4, 8, 16, 32, args.max_rows) if s <= args.max_rows}))
    eng.enable_compile_decode()
    t0 = time.perf_counter()
    eng.capture(sizes)
    return eng, time.perf_counter() - t0


def pool_bytes(eng) -> int:
    if not eng.pool_k:
        return 0
    one = eng.pool_k[0]
    return one.numel() * one.element_size() * len(eng.pool_k) * 2


def mem_report(eng) -> dict:
    free, total = torch.cuda.mem_get_info()
    return {
        "torch_allocated_gib": round(torch.cuda.memory_allocated() / GiB, 3),
        "torch_reserved_gib": round(torch.cuda.memory_reserved() / GiB, 3),
        "driver_free_gib": round(free / GiB, 3),
        "driver_used_gib": round((total - free) / GiB, 3),
        "card_gib": round(total / GiB, 3),
        "pool_gib": round(pool_bytes(eng) / GiB, 3),
        "blocks": eng.nb,
        "kv_tokens": eng.nb * eng.block_size,
    }


def prompt_of(length: int, salt: int) -> list[int]:
    # 每个长度用不同的起点，避免前缀缓存/块复用带来"白捡"的命中
    base = 1000 + (salt % 9000)
    return [(base + i) % 150000 for i in range(length)]


def drain(rt, handles, limit_s: float = 600.0) -> float:
    t0 = time.perf_counter()
    while any(not h.done for h in handles):
        busy = rt.step_once()
        if not busy:
            time.sleep(0.0005)
        if time.perf_counter() - t0 > limit_s:
            raise TimeoutError("drain 超时")
    return time.perf_counter() - t0


def itl_of(h) -> float:
    """首 token 之后，每个 token 的平均间隔（tok_times 是同步时刻，抖动大，用平均更稳）。"""
    n = len(h.tokens)
    if n < 2 or not h.t_first or not h.t_done:
        return 0.0
    return (h.t_done - h.t_first) * 1000.0 / (n - 1)


def mode_ctx(eng, args, cfg_cls, runtime_cls) -> list[dict]:
    cfg = cfg_cls(num_blocks=eng.nb, block_size=args.block_size, max_running=args.max_rows,
                  max_waiting=args.max_rows, max_prefill_tokens=args.prefill_tokens,
                  max_prefill_batch=args.prefill_batch, max_model_len=args.max_model_len,
                  default_max_new=args.output_len, admit_mode="continuous",
                  prefix_cache=False)
    rt = runtime_cls(eng, cfg)

    # 先跑一条短的把 inductor / 首次分配 / 令牌化路径都热身掉，否则第一条的 TTFT 里混着编译
    warm = rt.submit(prompt_of(64, 7), max_new=2)
    while not warm.done:
        rt.step_once()

    rows: list[dict] = []
    for length in args.lengths:
        if length + args.output_len > args.max_model_len:
            print(f"{length:>6} 跳过：超过 max_model_len {args.max_model_len}")
            continue
        need_blocks = -(-(length + args.output_len) // args.block_size)
        if need_blocks > eng.nb:
            print(f"{length:>6} 跳过：要 {need_blocks} 块 > 池 {eng.nb}")
            continue
        h = rt.submit(prompt_of(length, length), max_new=args.output_len)
        # 单条：第一步 prefill（可能分多个 chunk），之后的步就是 decode
        t0 = time.perf_counter()
        while not h.done:
            rt.step_once()
        wall = time.perf_counter() - t0
        ttft = (h.t_first - h.t_submit) * 1000.0 if h.t_first else 0.0
        rec = {
            "length": length,
            "blocks_per_req": need_blocks,
            "ttft_ms": round(ttft, 1),
            "wall_ms": round(wall * 1000.0, 1),
            "itl_ms": round(itl_of(h), 2),
            "e2e_ms": round((h.t_done - h.t_submit) * 1000.0, 1),
            "tok_s": round(len(h.tokens) / max(wall, 1e-9), 2),
            "prefill_tok_s": round(length / max(ttft / 1000.0, 1e-9), 0),
            "steps": rt.n_steps,
        }
        free, _ = torch.cuda.mem_get_info()
        rec["driver_free_gib"] = round(free / GiB, 3)
        rows.append(rec)
        print(f"{length:>6}  TTFT {rec['ttft_ms']:>9.1f} ms  ITL {rec['itl_ms']:>6.2f} ms  "
              f"prefill {rec['prefill_tok_s']:>7.0f} tok/s  墙钟 {rec['wall_ms']:>8.1f} ms  "
              f"空闲 {rec['driver_free_gib']:.2f} GiB")
        rt.reset_stats() if hasattr(rt, "reset_stats") else None
    return rows


def mode_cap(eng, args, cfg_cls, runtime_cls) -> list[dict]:
    """固定长度，提交"刚好装得下 + 2"条，看第几条开始只能排队（= 显存成为瓶颈的时刻）。"""
    length = args.length
    need = -(-(length + args.output_len) // args.block_size)
    cap = eng.nb // need
    n = args.concurrency or (cap + 2)
    print(f"长度 {length}：每条 {need} 块（{need * 192 // 1024} MiB），池 {eng.nb} 块 "
          f"→ 理论上限 {cap} 条；本次提交 {n} 条")
    cfg = cfg_cls(num_blocks=eng.nb, block_size=args.block_size, max_running=n + 4,
                  max_waiting=max(n + 4, 1024), max_prefill_tokens=args.prefill_tokens,
                  max_prefill_batch=args.prefill_batch, max_model_len=args.max_model_len,
                  default_max_new=args.output_len, admit_mode="continuous",
                  prefix_cache=False)
    rt = runtime_cls(eng, cfg)
    handles = [rt.submit(prompt_of(length, length + i), max_new=args.output_len)
               for i in range(n)]
    t0 = time.perf_counter()
    for _ in range(args.probe_steps):
        rt.step_once()
        if not rt.sched.waiting:
            break
    wall = time.perf_counter() - t0
    running = len(rt.sched.running)
    waiting = len(rt.sched.waiting)
    free, total = torch.cuda.mem_get_info()
    rec = {
        "length": length, "submitted": n, "cap": cap,
        "running": running, "waiting": waiting,
        "preemptions": int(getattr(rt.sched, "n_preempt", 0)),
        "wall_s": round(wall, 3),
        "blocks_per_req": need,
        "driver_used_gib": round((total - free) / GiB, 3),
        "free_gib": round(free / GiB, 3),
    }
    print(f"  {wall * 1000:.0f} ms 后：运行 {running} 条、排队 {waiting} 条、抢占 {rec['preemptions']} 次，"
          f"驱动已用 {rec['driver_used_gib']:.2f} GiB（空闲 {rec['free_gib']:.2f}）")
    return [rec]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["ctx", "cap"], default="ctx")
    ap.add_argument("--num-blocks", type=int, default=16384)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-rows", type=int, default=32)
    ap.add_argument("--kv-dtype", choices=["fp16", "int8"], default="fp16",
                    help="int8 会把每块 KV 从 192 KiB 压到 96 KiB（容量 ×2，字节减半）")
    ap.add_argument("--calib-tokens", type=int, default=2048,
                    help="int8 标定用的 token 数（越多越稳，1024–4096）")
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--lengths", default="512,1024,2048,4096,8192,16384")
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--concurrency", type=int, default=0)
    ap.add_argument("--output-len", type=int, default=8)
    ap.add_argument("--prefill-tokens", type=int, default=1024)
    ap.add_argument("--prefill-batch", type=int, default=8)
    ap.add_argument("--timeout-s", type=float, default=300.0)
    ap.add_argument("--skip-graph", action="store_true",
                    help="只测显存/容量时不建图（省 70 s 构建时间，速度数字不作数）")
    ap.add_argument("--probe-steps", type=int, default=40,
                    help="cap 模式只推进这么多步就统计排队情况")
    ap.add_argument("--tag", default="long_ctx")
    args = ap.parse_args()
    args.lengths = [int(x) for x in args.lengths.split(",") if x.strip()]

    from runtime import RuntimeConfig, ServingRuntime

    torch._dynamo.config.recompile_limit = 64
    torch._dynamo.config.cache_size_limit = 64

    mem0 = mem_report(type("E", (), {"pool_k": [], "nb": 0, "block_size": 16})())
    print(f"建引擎前：驱动已用 {mem0['driver_used_gib']:.2f} / {mem0['card_gib']:.2f} GiB")

    eng, build_s = build(args.model, args)
    mem = mem_report(eng)
    print(f"引擎建好（图 {build_s:.1f} s）：权重+池+图 = torch {mem['torch_allocated_gib']:.2f} GiB，"
          f"驱动视角已用 {mem['driver_used_gib']:.2f} / {mem['card_gib']:.2f} GiB，"
          f"池 {mem['pool_gib']:.2f} GiB（{mem['blocks']} 块 = {mem['kv_tokens']} token 的 KV）")
    print(f"每块 ≈ {pool_bytes(eng) / max(eng.nb, 1) / 1024:.1f} KiB，"
          f"每 1k token ≈ {pool_bytes(eng) / max(eng.nb, 1) * 1000 / 16 / 1024 ** 2:.1f} MiB")

    if args.mode == "ctx":
        rows = mode_ctx(eng, args, RuntimeConfig, ServingRuntime)
    else:
        rows = mode_cap(eng, args, RuntimeConfig, ServingRuntime)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{args.tag}_{args.mode}.json"
    path.write_text(json.dumps({"mem": mem, "rows": rows}, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    print(f"→ {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
