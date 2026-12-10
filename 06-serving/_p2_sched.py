"""第三步：CPU 调度侧的 profile，以及调度优化的逐级对照。

GPU 侧已经定过：启动占主导 → CUDA Graph；图之后剩下的 kernel 间隙 → compile
融合（见 `_p1_gpu_opt.py`）。这一层换一个问题：**一步到底由谁驱动，GPU 有
多少时间在等 CPU？**

profile 的手段（与 GPU 侧同一套思路，只看"谁在等谁"）：
  - 每步 `step_once()` 的墙钟（host 侧）
  - 同期 GPU 利用率（nvidia-smi 采样，20 ms 一次）
  - 步数 × 单步 GPU 时间 vs 整段墙钟 → GPU 空闲份额

然后逐级打开调度层已有的开关，每一级都只改一个变量：
  L0  基线：wave 准入（一波跑完才补位）、关前缀缓存、eager
  L1  + CUDA Graph（多尺寸）
  L2  + continuous batching（槽一空就补位）
  L3  + 前缀缓存（共享前缀命中 → prefill 少算）
  L4  + chunked prefill（长 prompt 切块，压 TTFT 尖峰；用块大小换尖峰）

用法：
    python _p2_sched.py --model ~/.cache/.../snapshots/<hash>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import threading
import time
from pathlib import Path

import torch

OUT_DIR = Path(__file__).resolve().parent / "data"
SHARED = 192


class GpuSampler:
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
            except Exception:                       # noqa: BLE001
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


def run_level(engine, cfg, items, warmup: int = 2) -> dict:
    from runtime import ServingRuntime

    rt = ServingRuntime(engine, cfg)

    def drain(handles) -> None:
        while any(not h.done for h in handles):
            if not rt.step_once():
                time.sleep(0.0005)

    # 预热：刻意用不同 token，别把前缀缓存预热掉
    drain([rt.submit(list(range(5000, 5000 + 32)), max_new=4) for _ in range(warmup)])

    handles = [rt.submit(it.prompt_ids, max_new=it.output_len) for it in items]
    t0 = time.perf_counter()
    host_ms = 0.0
    with GpuSampler() as sampler:
        while any(not h.done for h in handles):
            t1 = time.perf_counter()
            busy = rt.step_once()
            host_ms += (time.perf_counter() - t1) * 1000.0
            if not busy:
                time.sleep(0.0005)
    wall = time.perf_counter() - t0

    done = [h for h in handles if h.done]
    tokens = sum(len(h.tokens) for h in done)
    ttft = sorted(h.ttft_ms for h in done if h.ttft_ms > 0)
    itl = sorted(h.itl_ms for h in done if h.itl_ms > 0)
    e2e = sorted(h.e2e_ms for h in done if h.e2e_ms > 0)

    def pct(values: list[float], p: float) -> float:
        if not values:
            return 0.0
        k = max(0, min(len(values) - 1, int(round((len(values) - 1) * p / 100.0))))
        return values[k]

    # 输出指纹：逐级优化的不只是速度，**生成的 token 必须一模一样**。
    digest = hashlib.sha1()
    for h in done:
        digest.update(",".join(str(t) for t in h.tokens).encode())
        digest.update(b"|")

    return {
        "wall_s": round(wall, 3),
        "tokens": tokens,
        "tok_s": round(tokens / wall, 1),
        "steps": rt.n_steps,
        "host_step_ms": round(host_ms, 1),
        "gpu_util_pct": round(sampler.mean, 1),
        "ttft_p50": round(pct(ttft, 50), 1),
        "ttft_p99": round(pct(ttft, 99), 1),
        "itl_p50": round(pct(itl, 50), 2),
        "e2e_p99": round(pct(e2e, 99), 1),
        "prefix_hit": rt.sched.n_prefix_hit_tokens,
        "preempt": rt.sched.n_preempt,
        "sig": digest.hexdigest()[:12],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--requests", type=int, default=48)
    ap.add_argument("--prompt-len", type=int, default=256)
    ap.add_argument("--output-len", type=int, default=64)
    ap.add_argument("--max-running", type=int, default=16)
    ap.add_argument("--num-blocks", type=int, default=2048)
    ap.add_argument("--out", default=str(OUT_DIR / "sched_opt.json"))
    args = ap.parse_args()

    import workload
    from engine import PagedEngine
    from runtime import RuntimeConfig

    eng = PagedEngine(args.model, num_blocks=args.num_blocks, block_size=16,
                      max_rows=args.max_running)
    ids = eng.tokenizer("请介绍一下你自己。" * 32)["input_ids"][: args.prompt_len]
    ids = (ids * (args.prompt_len // max(1, len(ids)) + 1))[: args.prompt_len]

    items = workload.generate(workload.WorkloadSpec(
        n_requests=args.requests, qps=0.0,
        prompt=workload.LengthDist(median=args.prompt_len, sigma=0.05,
                                   lo=args.prompt_len, hi=args.prompt_len),
        output=workload.LengthDist(median=args.output_len, sigma=0.2,
                                   lo=args.output_len, hi=args.output_len),
        seed=7), 32000)
    # 所有 prompt 共享前 SHARED 个 token，给前缀缓存一个能命中的负载
    pre = list(range(1000, 1000 + SHARED))
    for it in items:
        it.prompt_ids[:SHARED] = pre

    def cfg(**kw) -> RuntimeConfig:
        base = dict(num_blocks=args.num_blocks, block_size=16,
                    max_running=args.max_running, max_prefill_tokens=1024,
                    default_max_new=args.output_len)
        base.update(kw)
        return RuntimeConfig(**base)

    levels = [
        ("L0 基线 wave+eager", cfg(admit_mode="wave", prefix_cache=False), False),
        ("L1 +CUDA Graph", cfg(admit_mode="wave", prefix_cache=False), True),
        ("L2 +continuous", cfg(admit_mode="continuous", prefix_cache=False), True),
        ("L3 +前缀缓存", cfg(admit_mode="continuous", prefix_cache=True), True),
        ("L4 +chunked(128)", cfg(admit_mode="continuous", prefix_cache=True,
                                 max_prefill_tokens=128), True),
    ]

    rows = []
    graph_on = False
    for name, c, need_graph in levels:
        if need_graph and not graph_on:
            eng.capture()
            graph_on = True
        res = run_level(eng, c, items)
        res["level"] = name
        rows.append(res)
        print(f"  {name:<22} {res['tok_s']:>7.1f} tok/s  "
              f"TTFT {res['ttft_p50']:>6.1f}/{res['ttft_p99']:>6.1f} ms  "
              f"ITL {res['itl_p50']:>5.2f} ms  steps {res['steps']:>4}  "
              f"util {res['gpu_util_pct']:>5.1f}%  host {res['host_step_ms']:>7.0f} ms  "
              f"命中 {res['prefix_hit']}")

    # ---- L5：decode 走 torch.compile，再捕获图 = 所有优化叠满 ----
    t0 = time.perf_counter()
    eng.enable_compile_decode()
    eng.capture()
    build_s = time.perf_counter() - t0
    res = run_level(eng, cfg(admit_mode="continuous", prefix_cache=True), items)
    res["level"] = "L5 +compile(decode)+图"
    res["compile_s"] = round(build_s, 1)
    rows.append(res)
    print(f"  {res['level']:<22} {res['tok_s']:>7.1f} tok/s  "
          f"TTFT {res['ttft_p50']:>6.1f}/{res['ttft_p99']:>6.1f} ms  "
          f"ITL {res['itl_p50']:>5.2f} ms  steps {res['steps']:>4}  "
          f"util {res['gpu_util_pct']:>5.1f}%  host {res['host_step_ms']:>7.0f} ms  "
          f"命中 {res['prefix_hit']}  （编译+捕获 {build_s:.0f} s）")

    base_sig = rows[0]["sig"]
    same = [row["level"] for row in rows if row["sig"] == base_sig]
    # 逐 token 相同**不是**判据：这个引擎多请求并行时自己就不逐位可复现
    # （README §0.5 有实测：同一路径连跑两遍吻合率 7%–27%）。这里只记录。
    print(f"\n输出指纹（仅记录，不作判据，见 README §0.5）："
          f"{len(same)}/{len(rows)} 级与 L0 相同"
          f"{'' if len(same) == len(rows) else '：' + str([r['level'] for r in rows if r['sig'] != base_sig])}")
    payload = {"model": args.model, "requests": args.requests,
               "prompt_len": args.prompt_len, "output_len": args.output_len,
               "shared_prefix": SHARED, "levels": rows}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"结果写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
