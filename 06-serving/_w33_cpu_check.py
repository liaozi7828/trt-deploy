"""_w33_cpu_check.py —— prefill 的固定开销 F 是 CPU 派发还是 GPU 计算？

为什么必须分清：
  `_w32_prefill_F.py` 测得 F ≈ 32 ms、且在 T=64..256 上几乎不变（31.75 / 31.77 / 32.61）。
  这条"平的"曲线有两种完全不同的解释：
    ① CPU 派发占满（每层几十个 ATen 算子，Python 一层层走）→ **CUDA Graph 能救**
    ② GPU 有个与 T 无关的大开销（某个 kernel 固定很慢）→ **图救不了**

  第一版判据（wall vs process_time，两者都把 `synchronize()` 包在计时窗里）**不可靠**：
  `cudaDeviceSynchronize` 默认是**自旋等待**，等 GPU 的时间也会被算成 CPU 时间，
  于是任何情况下 cpu/wall 都接近 1 —— 这个指标自己把两种情形抹平了。

  所以这里改成三个独立的量：
    enq  = 只包住 launch（不含 sync）的 process_time  → 真·派发成本
    gpu  = cuda.Event 在流上夹出来的毫秒数             → 真·GPU 干活时间
    wall = launch + sync 的墙钟
  判据：
    enq ≈ wall 且 gpu ≪ wall  → CPU 瓶颈（图能救）
    gpu ≈ wall → GPU 瓶颈（图救不了）

用法：
  ~/.venvs/torch/bin/python _w33_cpu_check.py --model "$M"
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch
from transformers import AutoTokenizer

import engine as E

LOREM = (
    "自动驾驶的感知系统要把摄像头、激光雷达和毫米波雷达的数据对齐到同一个坐标系，"
    "然后在这个统一的空间里做检测、跟踪和预测。推理部署要解决的问题是："
    "把训练好的模型放到车端的算力上，在固定的延迟预算内跑完这一整条链路。"
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--repeats", type=int, default=7)
    args = ap.parse_args()

    bs = 16
    eng = E.PagedEngine(args.model, num_blocks=4096, block_size=bs,
                        max_rows=16, kv_dtype="fp16")
    tok = AutoTokenizer.from_pretrained(args.model)
    ids: list[int] = []
    while len(ids) < 1040:
        ids.extend(tok(LOREM, add_special_tokens=False)["input_ids"])

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)

    print(f"{'T':>6} {'enq ms':>8} {'gpu ms':>8} {'wall ms':>8}  "
          f"{'gpu/wall':>8}  判定")
    for T in (64, 256, 1024):
        need = (T + bs - 1) // bs + 1
        bl = list(range(need))
        eng.prefill(0, ids[:T], 0, bl)      # 预热
        torch.cuda.synchronize()

        enqs, gpus, walls = [], [], []
        for _ in range(args.repeats):
            c0 = time.process_time()
            t0 = time.perf_counter()
            ev0.record()
            eng.prefill(0, ids[:T], 0, bl)
            ev1.record()
            t1 = time.perf_counter()
            c1 = time.process_time()
            torch.cuda.synchronize()
            walls.append((time.perf_counter() - t0) * 1000.0)
            enqs.append((c1 - c0) * 1000.0)
            gpus.append(ev0.elapsed_time(ev1))

        enq, gpu, wall = (statistics.median(enqs), statistics.median(gpus),
                          statistics.median(walls))
        if gpu > 0.8 * wall:
            verdict = "GPU 瓶颈（图救不了）"
        elif enq > 0.8 * wall:
            verdict = "CPU 瓶颈（图能救）"
        else:
            verdict = "CPU/GPU 各半"
        print(f"{T:>6} {enq:>8.2f} {gpu:>8.2f} {wall:>8.2f} {gpu / wall:>8.2f}  "
              f"{verdict}")

    print("\nenq = 只包住 launch 的本进程 CPU 时间（不含 sync，所以不含自旋等待）")
    print("gpu = cuda.Event 夹出的流上耗时（不含 CPU 派发）")
    print("wall= 两者按流水叠加后的墙钟")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
