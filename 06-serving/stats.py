"""指标：分位数、滑动窗口速率、Prometheus 文本输出。

纯 Python，不依赖 numpy/torch —— 可以在没有 GPU 的机器上跑测试。

为什么不用现成的 prometheus_client：这条链路只需要"能用 curl 抓到、能被
Prometheus 抓走"的最小子集，自己写 60 行比引一个依赖更容易看清每个数怎么来的。
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field


def percentile(sorted_xs: list[float], p: float) -> float:
    """线性插值分位数（与 numpy.percentile 的默认口径一致）。

    注意：**空列表返回 0.0**，调用方要自己检查 count。
    """
    if not sorted_xs:
        return 0.0
    if not 0.0 <= p <= 100.0:
        raise ValueError(f"p 必须在 [0, 100]，收到 {p}")
    if len(sorted_xs) == 1:
        return float(sorted_xs[0])
    pos = (len(sorted_xs) - 1) * p / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_xs[lo])
    frac = pos - lo
    return float(sorted_xs[lo] * (1.0 - frac) + sorted_xs[hi] * frac)


@dataclass
class Dist:
    """一维样本收集器。样本量有上限，超了按"每两个丢一个"降采样。

    降采样会让分位数有一点点偏差，但内存不炸；`dropped` 会如实报出来。
    """

    max_samples: int = 200_000
    xs: list[float] = field(default_factory=list)
    dropped: int = 0
    _stride: int = 1
    _seen: int = 0

    def observe(self, v: float) -> None:
        self._seen += 1
        if self._seen % self._stride != 0:
            return
        self.xs.append(float(v))
        if len(self.xs) > self.max_samples:
            before = len(self.xs)
            self.xs = self.xs[::2]
            self.dropped += before - len(self.xs)
            self._stride *= 2

    @property
    def count(self) -> int:
        return self._seen

    def summary(self) -> dict[str, float]:
        if not self.xs:
            return {"count": 0.0, "min": 0.0, "p50": 0.0, "p90": 0.0,
                    "p95": 0.0, "p99": 0.0, "max": 0.0, "mean": 0.0}
        s = sorted(self.xs)
        return {
            "count": float(self._seen),
            "min": s[0],
            "p50": percentile(s, 50),
            "p90": percentile(s, 90),
            "p95": percentile(s, 95),
            "p99": percentile(s, 99),
            "max": s[-1],
            "mean": sum(s) / len(s),
        }

    def fmt(self, unit: str = "ms") -> str:
        d = self.summary()
        if d["count"] == 0:
            return "（无样本）"
        return (
            f"p50 {d['p50']:.1f} / p95 {d['p95']:.1f} / p99 {d['p99']:.1f} / "
            f"max {d['max']:.1f} {unit}  (n={int(d['count'])})"
        )


@dataclass
class RateMeter:
    """滑动窗口速率：只保留 window 秒内的样本。"""

    window: float = 5.0
    _ev: deque[tuple[float, float]] = field(default_factory=deque)

    def add(self, amount: float = 1.0, now: float | None = None) -> None:
        self._ev.append((time.perf_counter() if now is None else now, float(amount)))
        self._trim(time.perf_counter() if now is None else now)

    def _trim(self, now: float) -> None:
        cut = now - self.window
        while self._ev and self._ev[0][0] < cut:
            self._ev.popleft()

    def rate(self, now: float | None = None) -> float:
        now = time.perf_counter() if now is None else now
        self._trim(now)
        if not self._ev:
            return 0.0
        span = max(1e-6, now - self._ev[0][0])
        # 窗口还没满时用实际跨度，避免刚启动时把速率算高
        span = min(span, self.window) if span > 0 else 1e-6
        return sum(v for _, v in self._ev) / span


class Counter:
    def __init__(self, name: str, help_: str = "", labels: dict[str, str] | None = None):
        self.name, self.help, self.labels = name, help_, labels or {}
        self.value = 0.0

    def inc(self, n: float = 1.0) -> None:
        self.value += n


class Gauge:
    def __init__(self, name: str, help_: str = "", labels: dict[str, str] | None = None):
        self.name, self.help, self.labels = name, help_, labels or {}
        self.value = 0.0

    def set(self, v: float) -> None:
        self.value = float(v)

    def inc(self, n: float = 1.0) -> None:
        self.value += n


class Histogram:
    """固定桶的直方图。桶边界按"毫秒"给，符合这条链路的所有指标。"""

    DEFAULT_BUCKETS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)

    def __init__(self, name: str, help_: str = "", buckets=DEFAULT_BUCKETS,
                 labels: dict[str, str] | None = None):
        self.name, self.help, self.labels = name, help_, labels or {}
        self.buckets = tuple(sorted(float(b) for b in buckets))
        self.counts = [0] * len(self.buckets)
        self.sum = 0.0
        self.count = 0

    def observe(self, v: float) -> None:
        v = float(v)
        self.sum += v
        self.count += 1
        for i, b in enumerate(self.buckets):
            if v <= b:
                self.counts[i] += 1
                return

    def render(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} histogram"]
        cum = 0
        for b, c in zip(self.buckets, self.counts):
            cum += c
            lines.append(
                f"{self.name}_bucket"
                f"{_fmt_labels({**self.labels, 'le': _num(b)})} {cum}"
            )
        lines.append(
            f"{self.name}_bucket"
            f"{_fmt_labels({**self.labels, 'le': '+Inf'})} {self.count}"
        )
        lines.append(f"{self.name}_sum{_fmt_labels(self.labels)} {_num(self.sum)}")
        lines.append(f"{self.name}_count{_fmt_labels(self.labels)} {self.count}")
        return lines


def _num(v: float) -> str:
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return repr(float(v))


def _esc(v: str) -> str:
    return v.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _fmt_labels(d: dict[str, str]) -> str:
    if not d:
        return ""
    inner = ",".join(f'{k}="{_esc(str(v))}"' for k, v in sorted(d.items()))
    return "{" + inner + "}"


def _merge(a: dict[str, str], b: dict[str, str]) -> str:
    return _fmt_labels({**a, **b})


class Metrics:
    """一个最小的指标注册表 + 线程安全的渲染。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counters: dict[str, Counter] = {}
        self.gauges: dict[str, Gauge] = {}
        self.histograms: dict[str, Histogram] = {}
        self.lat_ttft = Dist()
        self.lat_itl = Dist()
        self.lat_e2e = Dist()
        self.lat_queue = Dist()
        self.lat_prefill = Dist()
        self.tokens_total = 0
        self.gen_requests = Counter("serving_requests_total", "已完成的请求数")
        self.rejected = Counter("serving_rejected_total", "因队列满被拒绝的请求数")
        self.preemptions = Counter("serving_preemptions_total",
                                   "被抢占（recompute）的次数")
        self.arrivals = RateMeter(window=5.0)
        self.token_rate = RateMeter(window=5.0)

    # --- 注册/更新 -------------------------------------------------------
    def counter(self, name: str, help_: str = "") -> Counter:
        with self._lock:
            c = self.counters.get(name)
            if c is None:
                c = self.counters[name] = Counter(name, help_)
            return c

    def gauge(self, name: str, help_: str = "") -> Gauge:
        with self._lock:
            g = self.gauges.get(name)
            if g is None:
                g = self.gauges[name] = Gauge(name, help_)
            return g

    def histogram(self, name: str, help_: str = "") -> Histogram:
        with self._lock:
            h = self.histograms.get(name)
            if h is None:
                h = self.histograms[name] = Histogram(name, help_)
            return h

    # --- 渲染 ------------------------------------------------------------
    def render(self) -> str:
        with self._lock:
            lines: list[str] = []
            for c in self.counters.values():
                lines.append(f"# HELP {c.name} {c.help}")
                lines.append(f"# TYPE {c.name} counter")
                lines.append(f"{c.name}{_fmt_labels(c.labels)} {_num(c.value)}")
            for g in self.gauges.values():
                lines.append(f"# HELP {g.name} {g.help}")
                lines.append(f"# TYPE {g.name} gauge")
                lines.append(f"{g.name}{_fmt_labels(g.labels)} {_num(g.value)}")
            for h in self.histograms.values():
                lines.extend(h.render())
            lines.append("# HELP serving_tokens_persec 最近 5 秒的生成 token 速率")
            lines.append("# TYPE serving_tokens_persec gauge")
            lines.append(f"serving_tokens_persec {self.token_rate.rate():.3f}")
            lines.append("# HELP serving_arrivals_persec 最近 5 秒的请求到达速率")
            lines.append("# TYPE serving_arrivals_persec gauge")
            lines.append(f"serving_arrivals_persec {self.arrivals.rate():.3f}")
            lines.append("# HELP serving_ttft_seconds 首 token 延迟")
            lines.append("# TYPE serving_ttft_seconds gauge")
            lines.append(f"serving_ttft_p50_seconds {self.lat_ttft.summary()['p50'] / 1000:.4f}")
            lines.append(f"serving_ttft_p99_seconds {self.lat_ttft.summary()['p99'] / 1000:.4f}")
            # 三个延迟分开暴露：线上 p99 突然涨时，先看是哪一段涨
            # （queue 涨 = 排不过来；itl 涨 = 解码变慢；e2e 单独涨 = 长尾请求）。
            lines.append("# HELP serving_itl_seconds 相邻 token 间隔")
            lines.append("# TYPE serving_itl_seconds gauge")
            lines.append(f"serving_itl_p50_seconds {self.lat_itl.summary()['p50'] / 1000:.4f}")
            lines.append(f"serving_itl_p99_seconds {self.lat_itl.summary()['p99'] / 1000:.4f}")
            lines.append("# HELP serving_e2e_seconds 端到端延迟")
            lines.append("# TYPE serving_e2e_seconds gauge")
            lines.append(f"serving_e2e_p50_seconds {self.lat_e2e.summary()['p50'] / 1000:.4f}")
            lines.append(f"serving_e2e_p99_seconds {self.lat_e2e.summary()['p99'] / 1000:.4f}")
            lines.append("# HELP serving_queue_seconds 排队等待（未开始算）")
            lines.append("# TYPE serving_queue_seconds gauge")
            lines.append(f"serving_queue_p50_seconds {self.lat_queue.summary()['p50'] / 1000:.4f}")
            lines.append(f"serving_queue_p95_seconds {self.lat_queue.summary()['p95'] / 1000:.4f}")
            return "\n".join(lines) + "\n"
