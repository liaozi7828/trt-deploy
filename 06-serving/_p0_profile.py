"""第一步：优化之前先 profile —— 谁在吃时间，是 kernel 内部还是"把 kernel 发出去"。

这台机器上 **CUPTI 不可用**（`CUPTI_ERROR_INVALID_DEVICE`，torch.profiler 的
CUDA activity 拿到 0 个事件，与 3D 项目那次同一台机器的同一条限制）。所以不能
直接读每个 kernel 的 GPU 时间，改用三条互相独立的证据：

1. **CPU 侧算子表**：`torch.profiler(activities=[CPU])` 只统计派发，给出每个
   ATen 算子的调用次数与 CPU 自耗时 —— 这是"发命令"的成本，CUPTI 坏不坏都能拿。
2. **阶段墙钟**：prefill / decode 各自同步计时的中位数。
3. **图消融**：同一段 decode 先 eager 再 CUDA Graph。图消掉的正是"每次调用
   的固定成本"，于是 `eager - graph` 就是可归因给启动（含部分 Python 派发）
   的时间上界，`graph` 那部分才是 GPU 真正算的（上界，因为图里仍有 kernel 间隙）。

三条一起看才下结论：
    launch_share ≈ (eager - graph) / eager
    busy_share   ≈ graph / eager

用法：
    python _p0_profile.py --model ~/.cache/.../snapshots/<hash>
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import threading
import time
from pathlib import Path

import torch

OUT_DIR = Path(__file__).resolve().parent / "data"


def measure_launch_us(repeats: int = 3, iters: int = 1000) -> float:
    """无 sync 连发 `x.add_(1.0)`，减掉空循环，取多轮最小值。

    不能 sync：那样测到的是"发出去 + 等它跑完"的往返时间，GPU 执行会混进来。
    """
    x = torch.zeros(1, device="cuda")
    for _ in range(50):
        x.add_(1.0)
    torch.cuda.synchronize()

    def timed(body) -> float:
        start = time.perf_counter()
        body()
        return time.perf_counter() - start

    best = float("inf")
    for _ in range(repeats):
        empty = timed(lambda: None)
        loop = timed(lambda: [x.add_(1.0) for _ in range(iters)])
        best = min(best, (loop - empty) / iters * 1e6)
    torch.cuda.synchronize()
    return best


def timed(fn, warm: int = 2, repeats: int = 3) -> float:
    """同步计时，返回中位毫秒。"""
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def cpu_profile(fn) -> list[dict]:
    """只统计 CPU 侧：每个算子的调用次数与自耗时（CUPTI 坏了也能用）。"""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU]) as prof:
        fn()
    torch.cuda.synchronize()

    rows = []
    for evt in prof.key_averages():
        if evt.count <= 0:
            continue
        cpu_us = getattr(evt, "self_cpu_time_total", 0.0)
        if cpu_us <= 0:
            continue
        rows.append({
            "name": evt.key,
            "calls": int(evt.count),
            "cpu_ms": round(cpu_us / 1000.0, 3),
        })
    rows.sort(key=lambda row: row["cpu_ms"], reverse=True)
    return rows


class GpuSampler:
    """后台每 20 ms 采一次 nvidia-smi 的 GPU 利用率，用来证明"GPU 在空转"。"""

    def __init__(self, interval_s: float = 0.02) -> None:
        self.interval_s = interval_s
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=3)
                self.samples.append(float(out.stdout.strip().splitlines()[0]))
            except Exception:                       # noqa: BLE001  采样失败不该影响测量
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self):
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5.0)

    @property
    def mean(self) -> float:
        return statistics.mean(self.samples) if self.samples else float("nan")


def build_rows(engine, ids: list[int], rows: int,
               steps: int = 8) -> tuple[list[list[int]], list[int]]:
    """给 `rows` 行各发一段块并 prefill，返回 (每行的块表, 每行最后一个 token)。

    块按"prompt + steps 步 decode"预留；只按 prompt 长度算会报
    "第 0 行 seq=17 需要 2 块，只给了 1 块"。绕过调度器，块号自己发。
    """
    need = (len(ids) + steps + engine.block_size) // engine.block_size + 1
    if need * rows > engine.num_blocks:
        raise SystemExit(f"块不够：{rows} 行 × {need} 块 > {engine.num_blocks}")
    blocks_list, toks = [], []
    for r in range(rows):
        bl = list(range(r * need, (r + 1) * need))
        toks.append(engine.prefill(r, ids, 0, bl))
        blocks_list.append(bl)
    return blocks_list, toks


def main() -> int:
    ap = argparse.ArgumentParser(description="优化前的 GPU profiling")
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--num-blocks", type=int, default=1024)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--out", default=str(OUT_DIR / "profile_baseline.json"))
    args = ap.parse_args()

    from engine import PagedEngine

    if not torch.cuda.is_available():
        raise SystemExit("这个脚本要在有 GPU 的机器上跑")

    print("== 0. 基线：还没做任何优化（eager、无图）")
    engine = PagedEngine(args.model, num_blocks=args.num_blocks,
                         block_size=args.block_size, max_rows=args.rows)
    ids = engine.tokenizer("请介绍一下你自己。" * 64)["input_ids"][: args.prompt_len]
    ids = (ids * (args.prompt_len // max(1, len(ids)) + 1))[: args.prompt_len]

    launch_us = measure_launch_us()
    print(f"   一次 kernel 启动的 CPU 开销：{launch_us:.2f} µs"
          f"（无 sync 连发 1000 次，3 轮取最小）")

    # ---- 阶段墙钟 + CPU 侧算子表 ----
    need = (len(ids) + args.steps + args.block_size) // args.block_size + 1
    prefill_blocks = list(range(0, need))

    def one_prefill():
        engine.prefill(0, ids, 0, prefill_blocks)

    one_prefill()
    prefill_wall = timed(one_prefill, warm=1)
    prefill_ops = cpu_profile(one_prefill)

    blocks_list, toks = build_rows(engine, ids, args.rows, args.steps)
    rids = list(range(args.rows))
    positions = [len(ids)] * args.rows

    def decode_n():
        engine.decode(rids, toks, positions, blocks_list)

    def decode_1():
        engine.decode([0], [toks[0]], [len(ids)], [blocks_list[0]])

    decode_n()
    decode_1()

    with GpuSampler() as sampler:
        wall16 = timed(decode_n, warm=2, repeats=3)
    idle16 = sampler.mean
    ops16 = cpu_profile(lambda: [decode_n() for _ in range(args.steps)])
    ops16 = [{**row, "calls": row["calls"] / args.steps,
              "cpu_ms": row["cpu_ms"] / args.steps} for row in ops16]

    with GpuSampler() as sampler1:
        wall1 = timed(decode_1, warm=2, repeats=3)
    idle1 = sampler1.mean
    ops1 = cpu_profile(lambda: [decode_1() for _ in range(args.steps)])
    ops1 = [{**row, "calls": row["calls"] / args.steps,
             "cpu_ms": row["cpu_ms"] / args.steps} for row in ops1]

    # ---- 图消融：eager - graph 就是启动成本的实测上界 ----
    engine.capture()
    graph_sizes = list(engine.graph_sizes)
    graph16 = timed(decode_n, warm=2, repeats=3)
    graph1 = timed(decode_1, warm=2, repeats=3)
    with GpuSampler() as sampler_g:
        graph16_g = timed(decode_n, warm=1, repeats=3)
    idle_g = sampler_g.mean
    graph16 = min(graph16, graph16_g)

    stages = []
    for name, wall, graph_wall, ops, util in (
            (f"prefill({len(ids)}tok)", prefill_wall, None, prefill_ops, None),
            (f"decode/{args.rows}行", wall16, graph16, ops16, idle16),
            ("decode/1行", wall1, graph1, ops1, idle1)):
        calls = sum(row["calls"] for row in ops)
        stage = {
            "stage": name,
            "wall_ms": round(wall, 3),
            "calls": round(calls, 1),
            "cpu_dispatch_ms": round(sum(row["cpu_ms"] for row in ops), 3),
            "gpu_util_pct": None if util is None else round(util, 1),
            "top_ops": ops[:10],
        }
        if graph_wall is not None:
            stage["graph_ms"] = round(graph_wall, 3)
            stage["launch_share"] = round((wall - graph_wall) / wall, 3)
            stage["busy_share"] = round(graph_wall / wall, 3)
            stage["speedup"] = round(wall / graph_wall, 3)
        stages.append(stage)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": args.model,
        "device": torch.cuda.get_device_name(0),
        "prompt_len": len(ids),
        "rows": args.rows,
        "launch_us": round(launch_us, 3),
        "graph_sizes": graph_sizes,
        "graph_util_pct": round(idle_g, 1),
        "stages": stages,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n== 1. 三个阶段（eager，未优化）")
    head = (f"{'stage':>16} {'wall ms':>9} {'calls':>7} {'dispatch ms':>12} "
            f"{'graph ms':>9} {'launch%':>8} {'GPU util':>9}")
    print(head)
    print("-" * len(head))
    for stage in stages:
        graph_ms = f"{stage['graph_ms']:.2f}" if "graph_ms" in stage else "-"
        launch = f"{100 * stage['launch_share']:.1f}%" if "launch_share" in stage else "-"
        util = f"{stage['gpu_util_pct']:.1f}%" if stage["gpu_util_pct"] is not None else "-"
        print(f"{stage['stage']:>16} {stage['wall_ms']:>9.2f} {stage['calls']:>7.0f} "
              f"{stage['cpu_dispatch_ms']:>12.2f} {graph_ms:>9} {launch:>8} {util:>9}")

    for stage in stages:
        print(f"\n== {stage['stage']}：CPU 侧派发耗时前 8 的算子")
        print(f"   {'op':<52} {'cpu ms':>8} {'calls':>7}")
        for row in stage["top_ops"][:8]:
            name = row["name"] if len(row["name"]) <= 50 else row["name"][:47] + "..."
            print(f"   {name:<52} {row['cpu_ms']:>8.3f} {row['calls']:>7.1f}")

    print(f"\n结果写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
