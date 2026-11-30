"""负载生成：长度分布 + 到达过程。

为什么不能只用"固定 prompt + 全部同时到达"：
  · 固定长度会把 batch 利用率、padding 浪费、chunked prefill 的收益全部抹平
  · 同时到达测出来的是**上限吞吐**（等于不开环的 batch 上限），不是服务能力
    —— 真正的服务指标是"在某个到达率下，p99 是多少、能撑到多高"

默认参数是"长尾分布"的经验形状，不是某个数据集的精确统计：中位数短、长尾到
几千 token。真实评测应当用 `--dataset sharegpt.json` 喂真实长度；脚本只在
没有数据集时用合成分布，并且**永远打印实际用的分布参数**。
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LengthDist:
    """对数正态长度分布。

    用中位数 + 形状参数描述，比 mean/std 更贴近真实 trace 的"短请求占多数、
    少数请求很长"。
    """

    median: float = 120.0
    sigma: float = 1.1          # 越大尾巴越长
    lo: int = 8
    hi: int = 2048

    def __post_init__(self) -> None:
        if self.median <= 0:
            raise ValueError(f"median 必须 > 0，收到 {self.median}")
        if self.sigma < 0:
            raise ValueError(f"sigma 不能为负，收到 {self.sigma}")
        if not 0 < self.lo <= self.hi:
            raise ValueError(f"需要 0 < lo <= hi，收到 lo={self.lo} hi={self.hi}")

    def sample(self, rng: random.Random) -> int:
        # lognormal 的中位数 = exp(mu) → mu = ln(median)
        v = rng.lognormvariate(math.log(self.median), self.sigma)
        return max(self.lo, min(self.hi, int(round(v))))

    def describe(self) -> str:
        return (
            f"lognormal(median={self.median:g}, sigma={self.sigma:g}, "
            f"clip=[{self.lo}, {self.hi}])"
        )


@dataclass
class WorkloadSpec:
    n_requests: int = 64
    qps: float = 8.0                    # 到达率；<=0 表示"全部同时到达"
    prompt: LengthDist = LengthDist()
    output: LengthDist = LengthDist(median=96.0, sigma=0.9, lo=4, hi=512)
    seed: int = 2027
    burst: int = 1                      # 每个到达时刻一次投放几条

    def __post_init__(self) -> None:
        if self.n_requests <= 0:
            raise ValueError(f"n_requests 必须 > 0，收到 {self.n_requests}")
        if self.burst <= 0:
            raise ValueError(f"burst 必须 > 0，收到 {self.burst}")


@dataclass
class GenRequest:
    rid: int
    prompt_len: int
    output_len: int
    arrival: float          # 相对开始的秒数
    prompt_ids: list[int]


def arrival_times(n: int, qps: float, rng: random.Random, burst: int = 1) -> list[float]:
    """泊松到达的相对时刻（秒），单调不减。

    `qps <= 0` 时全部为 0（同时到达，用于测上限吞吐）。
    """
    if qps <= 0:
        return [0.0] * n
    if burst > 1:
        qps = qps / burst
    t, out = 0.0, []
    for _ in range(n):
        t += rng.expovariate(qps)
        out.extend([t] * burst)
    return out[:n]


def generate(spec: WorkloadSpec, vocab_size: int) -> list[GenRequest]:
    """生成整批请求。固定 seed → 可复现。"""
    rng = random.Random(spec.seed)
    times = arrival_times(spec.n_requests, spec.qps, rng, spec.burst)
    reqs: list[GenRequest] = []
    for i, t in enumerate(times):
        plen = spec.prompt.sample(rng)
        olen = spec.output.sample(rng)
        reqs.append(
            GenRequest(
                rid=i,
                prompt_len=plen,
                output_len=olen,
                arrival=t,
                prompt_ids=[rng.randrange(vocab_size) for _ in range(plen)],
            )
        )
    return reqs


def load_lengths(path: str | Path) -> tuple[list[int], list[int]]:
    """从 JSON 读真实长度：`[{"prompt_len": .., "output_len": ..}, ...]`。

    支持 ShareGPT 那种会话语料预处理后的扁平格式；不在这里做 tokenize。
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path}: 期望非空列表")
    prompts, outputs = [], []
    for i, row in enumerate(raw):
        if not isinstance(row, dict):
            raise ValueError(f"{path}: 第 {i} 项不是对象")
        p = int(row.get("prompt_len", 0))
        o = int(row.get("output_len", 0))
        if p <= 0 or o <= 0:
            raise ValueError(f"{path}: 第 {i} 项长度非法 prompt={p} output={o}")
        prompts.append(p)
        outputs.append(o)
    return prompts, outputs


def summary(spec: WorkloadSpec, reqs: list[GenRequest]) -> str:
    pl = sorted(r.prompt_len for r in reqs)
    ol = sorted(r.output_len for r in reqs)
    span = reqs[-1].arrival if reqs else 0.0

    def q(xs: list[int], p: float) -> int:
        if not xs:
            return 0
        k = min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))
        return xs[k]

    return (
        f"负载：{len(reqs)} 条 · 到达率 {spec.qps:g} qps"
        f"{'（全部同时到达）' if spec.qps <= 0 else f' · 跨度 {span:.2f}s'} · "
        f"seed {spec.seed}\n"
        f"  输入长度 {spec.prompt.describe()} → p50 {q(pl, .5)} / "
        f"p95 {q(pl, .95)} / max {pl[-1] if pl else 0}\n"
        f"  输出长度 {spec.output.describe()} → p50 {q(ol, .5)} / "
        f"p95 {q(ol, .95)} / max {ol[-1] if ol else 0}"
    )
