"""看这台机的 GPU 在负载下到底跑到多少时钟（这台是笔记本 5060，会降频）。

用法：python3 _p24_clocks.py --seconds 20
旁边再开一个窗口 `nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,utilization.gpu
--format=csv,noheader -l 1` 就能对上时间。这里自己也采样一次（WSL 里 nvidia-smi 可用）。
"""
from __future__ import annotations

import argparse
import csv
import io
import subprocess
import threading
import time


def sample(stop: threading.Event, out: list[str]) -> None:
    while not stop.is_set():
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu,utilization.gpu",
                 "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5, check=False)
            line = r.stdout.strip().splitlines()[0] if r.stdout.strip() else "?"
            out.append(f"{time.strftime('%H:%M:%S')} {line}")
        except Exception as exc:                        # noqa: BLE001
            out.append(f"sample 失败 {exc}")
        time.sleep(0.5)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--size", type=int, default=4096)
    args = ap.parse_args()

    import torch
    a = torch.randn(args.size, args.size, dtype=torch.float16, device="cuda")
    b = torch.randn(args.size, args.size, dtype=torch.float16, device="cuda")
    stop, lines = threading.Event(), []
    t = threading.Thread(target=sample, args=(stop, lines), daemon=True)
    t.start()

    # 先烧 3 秒让时钟升上去，再开始算吞吐
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 3.0:
        a @ b
    torch.cuda.synchronize()

    n = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < args.seconds:
        a @ b
        n += 1
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    stop.set()
    t.join(timeout=2.0)

    flops = 2.0 * args.size ** 3 * n
    print(f"{args.size}^3 matmul × {n} 次，{dt:.2f} s → {flops/dt/1e12:.2f} TFLOP/s")
    print("时钟采样（每 0.5 s 一次）：")
    for line in lines[::2]:
        print("  " + line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
