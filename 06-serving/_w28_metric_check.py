"""核对 `/metrics` 的 TTFT 分位与每个请求自己记的 `ttft_ms` 是否同一口径。

背景：`_w27` 里客户端报 TTFT p50 119.59 ms，而 `/metrics` 报 31.5 ms（3.8×）。
两者都自称 TTFT，必须查清是"口径不同"还是"指标算错"。
"""
from __future__ import annotations

import statistics

from run_bench import FakeEngine
from runtime import RuntimeConfig, ServingRuntime

eng = FakeEngine(step_ms=6.0)
rt = ServingRuntime(eng, RuntimeConfig(max_running=16, max_prefill_tokens=1024))
rt.start()

hs = []
for i in range(32):
    hs.append(rt.submit(prompt=[1, 2, 3, 4] * 16, max_new=16))

for h in hs:
    rt.wait_done(h, timeout=120.0)

vals = sorted(h.ttft_ms for h in hs)
print(f"逐请求 ttft_ms 中位 = {statistics.median(vals):.2f} ms")
print(f"逐请求 queue_ms 中位 = {statistics.median(sorted(h.queue_ms for h in hs)):.2f} ms")
d = rt.metrics.lat_ttft.summary()
print("指标 lat_ttft.summary() =", {k: (round(v, 4) if isinstance(v, float) else v)
                                   for k, v in d.items()})
print("metrics_text 里的 ttft 行:")
for line in rt.metrics_text().splitlines():
    if "ttft" in line:
        print("   ", line)
rt.stop()
