"""runtime.py —— 服务运行时（纯 Python，不依赖 torch / FastAPI）。

它负责把三样东西缝在一起：

    Scheduler（决定谁跑） + Engine（真正算 KV） + 客户端句柄（谁在等 token）

为什么单独抽一层：`server.py` 只该做 HTTP 协议转换（JSON ↔ 文本、SSE 分帧），
`engine.py` 只该做 GPU 上的张量操作，两者之间的**生命周期**（提交、排队、
超时、取消、记账、指标）全部落在这里。这一层只有标准库依赖，所以能在没有
显卡的机器上跑完整的端到端测试（见 `_selftest_runtime.py`）。

线程模型（只有一条规则）：**只有一个线程调 `step_once`**，它持 `Scheduler`
的全部可变状态；其它线程只能通过 `submit` / `cancel` / `wait_tokens` 三个
入口进来，进出一律拿 `self._cond`。HTTP 侧于是可以随便并发。

一条请求的可见时间线（指标就是这么记的）：

    submit ──排队──> admit ──prefill──> first token ──decode...──> done
           └ queue_ms ┘      └────────── ttft_ms ──────────┘
                                                         └ e2e_ms ┘
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from blocks import BlockAllocator
from scheduler import Rejected, Request, Scheduler
from stats import Metrics


@dataclass
class RuntimeConfig:
    """服务端的容量参数。全部有默认值，CLI 可以覆盖。"""

    # 容量默认值来自实测（README §0.10、`_p40_step_scale.py` / `_p23_scale.py`）：
    #   192 行是一步"每行成本"的拐点（106.7 µs/行），512 行是 147.1 µs/行，
    #   吞吐 11961 -> 9142 tok/s。但用户要求按 512 开（单卡能装下的上限），
    #   所以默认给 512 行 + 16384 块（ctx 512 时 512 条刚好，池子约 3 GiB）。
    #   要回到吞吐最优就显式传 max_running=192 / num_blocks=8192。
    num_blocks: int = 16384
    block_size: int = 16
    max_running: int = 512
    max_waiting: int = 1024
    max_prefill_tokens: int = 1024
    max_prefill_batch: int = 16           # 一次 prefill 前向最多合几行
    prefill_chunk: int = 0                # 每条每步最多喂多少 token（0=不平分预算）
    max_model_len: int = 4096
    policy: str = "fcfs"                  # fcfs | short_first
    # continuous = 槽一空就补位；wave = 等这一波全部跑完才准入（对照组，见 Scheduler）
    admit_mode: str = "continuous"
    prefix_cache: bool = True
    default_max_new: int = 128
    eos_token: int | None = None
    include_eos: bool = False             # 回给用户时是否保留 EOS token
    request_timeout_s: float = 300.0      # <=0 关闭
    idle_sleep_s: float = 0.0005          # 驱动线程空转时的退让

    def check(self) -> None:
        if self.num_blocks <= 0:
            raise ValueError(f"num_blocks 必须 > 0，收到 {self.num_blocks}")
        if self.block_size <= 0:
            raise ValueError(f"block_size 必须 > 0，收到 {self.block_size}")
        if self.max_running <= 0:
            raise ValueError(f"max_running 必须 > 0，收到 {self.max_running}")
        if self.max_running > self.num_blocks:
            raise ValueError(
                f"max_running {self.max_running} > 块数 {self.num_blocks}："
                f"每个请求至少要一块，这个配置必然 OOM"
            )
        if self.default_max_new <= 0:
            raise ValueError(f"default_max_new 必须 > 0，收到 {self.default_max_new}")
        if self.max_prefill_tokens <= 0:
            raise ValueError(
                f"max_prefill_tokens 必须 > 0，收到 {self.max_prefill_tokens}")
        if self.prefill_chunk < 0:
            raise ValueError(
                f"prefill_chunk 必须 >= 0（0 = 不做公平切片），收到 {self.prefill_chunk}")
        if self.max_model_len < self.block_size:
            raise ValueError(
                f"max_model_len {self.max_model_len} 小于一个块 {self.block_size}")
        if self.admit_mode not in ("continuous", "wave"):
            raise ValueError(
                f"admit_mode 只支持 continuous / wave，收到 {self.admit_mode}")


@dataclass
class Handle:
    """HTTP 侧拿到的东西：一个 rid + 一个"取新 token"的窗口。

    两个游标各管一段，别混：
      · `n_synced`   —— 运行时已从 sched 抄进 `tokens` 的个数
      · `n_consumed` —— 客户端已经取走的个数
    """

    rid: int
    prompt_len: int
    max_new: int
    t_submit: float
    tokens: list[int] = field(default_factory=list)
    n_synced: int = 0
    n_consumed: int = 0
    done: bool = False
    error: str = ""
    finish_reason: str = ""
    cancelled: bool = False
    t_first: float = 0.0
    t_done: float = 0.0
    last_token_t: float = 0.0
    tok_times: list[float] = field(default_factory=list)
    t_admit: float = 0.0

    @property
    def itl_ms(self) -> float:
        """token 间隔的中位数（毫秒）。只有一个 token 时没有间隔，返回 0。"""
        if not self.tok_times:
            return 0.0
        xs = sorted(self.tok_times)
        n = len(xs)
        mid = n // 2
        return xs[mid] if n % 2 else 0.5 * (xs[mid - 1] + xs[mid])

    @property
    def ttft_ms(self) -> float:
        return (self.t_first - self.t_submit) * 1000.0 if self.t_first else 0.0

    @property
    def e2e_ms(self) -> float:
        return (self.t_done - self.t_submit) * 1000.0 if self.t_done else 0.0

    @property
    def queue_ms(self) -> float:
        """排队时长（提交 → 被调度器收进 running）。

        没被准入（还在等）时返回 -1，调用方不要把它当 0 用：0 表示"确实没排队"，
        -1 表示"还没排完"，混起来会把队列压力看成 0。
        """
        if not self.t_admit:
            return -1.0
        return max(0.0, (self.t_admit - self.t_submit) * 1000.0)

    @property
    def n_prompt(self) -> int:
        """prompt 的 token 数（HTTP 层报 usage 用）。"""
        return self.prompt_len

    def take_new(self) -> list[int]:
        """取走"已同步但还没被消费"的 token（**非阻塞**，同时推进 `n_consumed`）。

        ⚠️ 它和 `ServingRuntime.wait_tokens` 共享同一个游标，**只能二选一**：
        `wait_tokens` 自己就会推进 `n_consumed`，之后紧跟一个 `take_new()`
        只会拿到空列表——流式接口曾因此一个 token 都不吐（引擎照常在跑，
        `/metrics` 的步数也在涨，但发出去的只有 finish_reason）。
        流式用 `wait_tokens` 的返回值；非流式用 `generated_ids()`。
        """
        if self.n_consumed >= self.n_synced:
            return []
        out = self.tokens[self.n_consumed:self.n_synced]
        self.n_consumed = self.n_synced
        return out

    def generated_ids(self) -> list[int]:
        """已生成的全部 token（不管游标在哪）。非流式接口用它最省心。

        注意：`wait_done` 成功返回时**已经把游标推到底**（它会一次性把剩余
        token 全交给客户端），所以这里和 `consumed_text_ids()` 的内容等价；
        用这个只是因为"我要全部结果"这个意图更直白，不依赖游标状态。
        """
        return list(self.tokens)

    def consumed_text_ids(self) -> list[int]:
        """已经被客户端取走的 token（游标之前的部分）。

        流式下它等于"已经发出去的"；非流式下 `wait_done` 已把游标推到底，
        所以它等于全部生成结果。**不要**在这种语义下用它做"还没发"的判断。
        """
        return list(self.tokens[:self.n_consumed])


class ServingRuntime:
    """调度器 + 引擎 + 句柄表。线程安全的对外三个入口：submit / wait_tokens / cancel。"""

    def __init__(self, engine, cfg: RuntimeConfig | None = None) -> None:
        self.cfg = cfg or RuntimeConfig()
        self.cfg.check()
        self.engine = engine
        self.alloc = BlockAllocator(self.cfg.num_blocks, self.cfg.block_size)
        self.sched = Scheduler(
            self.alloc,
            max_running=self.cfg.max_running,
            max_waiting=self.cfg.max_waiting,
            max_prefill_tokens=self.cfg.max_prefill_tokens,
            max_prefill_batch=self.cfg.max_prefill_batch,
            prefill_chunk=self.cfg.prefill_chunk,
            max_model_len=self.cfg.max_model_len,
            policy=self.cfg.policy,
            prefix_cache=self.cfg.prefix_cache,
            eos_token=self.cfg.eos_token,
            admit_mode=self.cfg.admit_mode,
        )
        self.metrics = Metrics()
        self._g_running = self.metrics.gauge(
            "serving_running_requests", "当前在跑的请求数")
        self._g_waiting = self.metrics.gauge(
            "serving_waiting_requests", "当前排队的请求数")
        self._g_used_blocks = self.metrics.gauge(
            "serving_kv_used_blocks", "已占用的 KV 块数")
        self._g_free_blocks = self.metrics.gauge(
            "serving_kv_free_blocks", "空闲的 KV 块数")
        self._g_shared_blocks = self.metrics.gauge(
            "serving_kv_shared_blocks", "被多个请求共享的 KV 块数（CoW 池）")
        self._h_step = self.metrics.histogram(
            "serving_step_ms", "引擎单步耗时")
        # 步数用 counter（只增）：吞吐 = token/s 要靠 rate(serving_steps_total) 乘以
        # 每步 token 数算，histogram 的 _count 虽然也在涨，但含义是"被观测的样本数"，
        # 空转步不进 histogram，用它算吞吐会偏。
        self._c_steps = self.metrics.counter(
            "serving_steps_total", "调度步数（含空转步）")
        # 前缀命中率是 KV 缓存唯一值得盯的指标：它决定 prefill 摊到每 token 的成本。
        # 用 counter（只增）而不是 gauge，才能在 Prometheus 里 rate() 出"每秒省下多少
        # prefll token"；值从调度器取，调度器保证单调。
        self._c_prefix_hit = self.metrics.counter(
            "serving_prefix_hit_tokens_total", "前缀缓存命中的 prompt token 数")
        self._g_kv_ratio = self.metrics.gauge(
            "serving_kv_usage_ratio", "KV 块占用率（0–1）")
        self._g_cow = self.metrics.gauge(
            "serving_kv_cow_total", "共享块写时复制（CoW）的累计次数")
        self._c_status = {k: self.metrics.counter(
            "serving_requests_total", f"请求计数（status={k}）")
            for k in ("ok", "cancelled", "timeout", "rejected", "failed")}

        self._cond = threading.Condition()
        self._handles: dict[int, Handle] = {}
        self._reqs: dict[int, Request] = {}
        self._next_rid = 1
        self._stop = False
        self._thread: threading.Thread | None = None
        self.n_steps = 0
        self.engine_ms_total = 0.0
        self.last_plan = None                # 最近一步的 StepPlan（诊断用）

    # ------------------------------------------------------------- 提交
    def submit(self, prompt: list[int], max_new: int | None = None,
               priority: int = 0) -> Handle:
        """提交一条请求。队列满/超长会抛 `Rejected`（HTTP 侧转 429/400）。"""
        if not prompt:
            raise Rejected("prompt 不能为空")
        n = self.cfg.default_max_new if max_new is None else int(max_new)
        with self._cond:
            rid = self._next_rid
            self._next_rid += 1
            req = Request(rid=rid, prompt=list(prompt), max_new=n,
                          priority=priority, arrival=time.perf_counter())
            try:
                self.sched.submit(req)
            except Rejected:
                self._c_status["rejected"].inc()
                raise
            h = Handle(rid=rid, prompt_len=len(prompt), max_new=n,
                       t_submit=req.t_submit)
            self._handles[rid] = h
            self._reqs[rid] = req
            self.metrics.arrivals.add()
            self._cond.notify_all()
            return h

    # ------------------------------------------------------------- 一步
    def step_once(self, now: float | None = None) -> bool:
        """推进一个调度步。返回是否做了实际工作（空转时调用方可以 sleep）。"""
        now = time.perf_counter() if now is None else now
        t0 = time.perf_counter()
        with self._cond:
            for src, dst in self.sched.drain_copies():
                self.engine.copy_block(src, dst)
            if self.cfg.request_timeout_s > 0:
                self.sched.reap_timeouts(now, self.cfg.request_timeout_s)
            plan = self.sched.step(self.engine, now=now)
            self.last_plan = plan            # 调试/诊断用：最近一步到底做了什么
            self.n_steps += 1
            self._c_steps.inc()
            busy = not plan.is_empty()
            self._sync_all(time.perf_counter())
            self._publish_gauges()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.engine_ms_total += dt_ms
        if busy:
            self._h_step.observe(dt_ms)
        return busy

    def _sync_all(self, now: float) -> None:
        """把调度器里新产生的 token / 状态搬到句柄上，并唤醒等待者。"""
        changed = False
        for rid, h in self._handles.items():
            if h.done:
                continue
            req = self._reqs.get(rid)
            if req is None:
                continue
            if req.t_admit and not h.t_admit:
                h.t_admit = req.t_admit        # 排队时长只在这一刻之后才有意义
            fresh = req.out_tokens[h.n_synced:]
            if fresh:
                h.n_synced = len(req.out_tokens)
                if not h.t_first:
                    # 必须用"同步这一刻"的时间戳，而不是调度器规划时的时间戳：
                    # 后者是引擎干活**之前**取的，用它 TTFT 会变成 0.0x ms
                    # （prefill 的几十毫秒全被抹掉）。
                    h.t_first = now
                    self.metrics.lat_ttft.observe(h.ttft_ms)
                for tok in fresh:
                    h.tokens.append(tok)
                    if h.last_token_t:
                        h.tok_times.append((now - h.last_token_t) * 1000.0)
                        self.metrics.lat_itl.observe(h.tok_times[-1])
                    h.last_token_t = now
                    self.metrics.tokens_total += 1
                    self.metrics.token_rate.add()
                changed = True
            if req.done and not h.done:
                h.done = True
                h.t_done = req.t_done or now
                h.finish_reason = req.finish_reason or (
                    "cancelled" if req.cancelled else "done")
                h.cancelled = req.cancelled
                h.error = req.fail_reason
                # EOS 要不要回给用户：调度器把 EOS 追加进了 out_tokens。
                # 只有在"还没被客户端取走"时才允许摘掉（否则游标会错位）。
                if (h.finish_reason == "eos" and not self.cfg.include_eos
                        and h.tokens and h.tokens[-1] == self.cfg.eos_token
                        and len(h.tokens) > h.n_consumed):
                    h.tokens.pop()
                    h.n_synced -= 1
                self.metrics.lat_e2e.observe(h.e2e_ms)
                self.metrics.lat_queue.observe(
                    max(0.0, (req.t_admit - req.t_submit) * 1000.0))
                key = ("cancelled" if h.cancelled
                       else "timeout" if h.finish_reason == "timeout"
                       else "failed" if h.error else "ok")
                self._c_status[key].inc()
                self.metrics.gen_requests.inc()
                self.metrics.preemptions.value = self.sched.n_preempt
                changed = True
        if changed:
            self._cond.notify_all()

    def _publish_gauges(self) -> None:
        s = self.alloc.refresh_stats()
        self._g_running.set(self.sched.n_running)
        self._g_waiting.set(self.sched.n_waiting)
        self._g_used_blocks.set(s.used_blocks)
        self._g_free_blocks.set(self.cfg.num_blocks - s.used_blocks)
        self._g_shared_blocks.set(s.shared_blocks)
        self._g_kv_ratio.set(s.used_blocks / max(1, self.cfg.num_blocks))
        self._g_cow.set(s.n_cow)
        # 计数器不能用 inc()：这里是"从真值同步"，重复发布不能重复累加。
        self._c_prefix_hit.value = self.sched.n_prefix_hit_tokens

    # --------------------------------------------------------- 等待/取消
    def wait_tokens(self, h: Handle, timeout: float | None = None
                    ) -> tuple[list[int], bool]:
        """阻塞到"有新 token"或"结束"或超时。返回 (新 token, 是否结束)。

        已取过的 token 不会再返回（游标在句柄里）。超时不算错误：返回的空列表
        让上层决定是继续等、还是给客户端发一个 SSE keepalive 注释帧。
        """
        deadline = None if timeout is None else time.perf_counter() + timeout
        with self._cond:
            while not h.done and h.n_consumed >= len(h.tokens):
                remain = None if deadline is None else deadline - time.perf_counter()
                if remain is not None and remain <= 0:
                    break
                if not self._cond.wait(remain):
                    break
            fresh = h.tokens[h.n_consumed:]
            h.n_consumed = len(h.tokens)
            return fresh, h.done

    def wait_done(self, h: Handle, timeout: float | None = 60.0) -> Handle:
        """阻塞到请求结束（非流式接口用）。失败抛 RuntimeError，超时抛 TimeoutError。

        单独写一个而不是让调用方循环 `wait_tokens`，是因为"非流式"关心的是
        `done` 而不是"有没有新 token"——混用会让 token 被提前消费掉。
        成功返回时**会把游标推到底**（见函数末尾），也就是"剩下的 token 全交给
        调用方了"，这样非流式接口不会留下没人取的 token。
        """
        deadline = None if timeout is None else time.perf_counter() + timeout
        with self._cond:
            while not h.done:
                if h.error:
                    break
                remain = None if deadline is None else deadline - time.perf_counter()
                if remain is not None and remain <= 0:
                    raise TimeoutError(f"rid={h.rid} 等待 {timeout}s 仍未结束")
                self._cond.wait(remain if remain is not None else 0.5)
        if h.error:
            raise RuntimeError(h.error)
        # 非流式接口一次性把剩下所有 token 交给客户端
        h.n_consumed = max(h.n_consumed, len(h.tokens))
        return h

    def cancel(self, h: Handle | int, reason: str = "cancelled") -> bool:
        rid = h.rid if isinstance(h, Handle) else int(h)
        with self._cond:
            ok = self.sched.cancel(rid, reason=reason)
            self._sync_all(time.perf_counter())
            self._publish_gauges()
            return ok

    # ------------------------------------------------------------- 批处理
    def run_until_idle(self, timeout_s: float | None = None,
                       max_steps: int = 1_000_000) -> int:
        """离线模式：一直推进到没有活跃请求（压测/回放用，不起线程）。"""
        t_end = None if timeout_s is None else time.perf_counter() + timeout_s
        steps = 0
        while steps < max_steps:
            if self.sched.n_active == 0:
                break
            if t_end is not None and time.perf_counter() > t_end:
                break
            busy = self.step_once()
            steps += 1
            if not busy:
                time.sleep(self.cfg.idle_sleep_s)
        return steps

    # ------------------------------------------------------------- 线程
    def start(self) -> None:
        """起后台驱动线程（HTTP 服务用）。"""
        with self._cond:
            if self._thread is not None:
                return
            self._stop = False
            self._thread = threading.Thread(
                target=self._drive, name="serving-driver", daemon=True)
            self._thread.start()

    def _drive(self) -> None:
        while not self._stop:
            try:
                busy = self.step_once()
            except Exception as exc:                     # noqa: BLE001
                # 驱线程不能死：记下来，把在跑的请求标成失败，然后继续。
                with self._cond:
                    for h in self._handles.values():
                        if not h.done:
                            h.done = True
                            h.error = f"engine 异常: {type(exc).__name__}: {exc}"
                            h.finish_reason = "failed"
                    self._cond.notify_all()
                time.sleep(0.05)
                continue
            if not busy:
                time.sleep(self.cfg.idle_sleep_s)

    def stop(self, timeout: float = 5.0) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)

    # ------------------------------------------------------------- 观测
    def snapshot(self) -> dict:
        with self._cond:
            s = self.alloc.refresh_stats()
            d = self.metrics
            return {
                "steps": self.n_steps,
                "engine_ms_total": round(self.engine_ms_total, 1),
                "running": self.sched.n_running,
                "waiting": self.sched.n_waiting,
                "finished": len(self.sched.finished),
                "failed": len(self.sched.failed),
                "rejected": self.sched.n_rejected,
                "preempted": self.sched.n_preempt,
                "prefix_hit_tokens": self.sched.n_prefix_hit_tokens,
                "tokens": d.tokens_total,
                "kv": {
                    "blocks": s.num_blocks,
                    "block_size": s.block_size,
                    "used": s.used_blocks,
                    "free": s.num_blocks - s.used_blocks,
                    "peak": s.peak_used_blocks,
                    "shared": s.shared_blocks,
                    "cached": s.cached_blocks,
                    "free_runs": s.free_runs,
                    "cow": s.n_cow,
                },
                "latency_ms": {
                    "ttft": d.lat_ttft.summary(),
                    "itl": d.lat_itl.summary(),
                    "e2e": d.lat_e2e.summary(),
                    "queue": d.lat_queue.summary(),
                },
            }

    def metrics_text(self) -> str:
        with self._cond:
            # 抓取瞬间也要刷新 gauge：两次 step 之间的排队数/占用率变了就得反映出来，
            # 否则 Prometheus 上看到的是"上一个 step 结束时"的快照，排队会显得凭空消失。
            self._publish_gauges()
            return self.metrics.render()


if __name__ == "__main__":                     # pragma: no cover
    raise SystemExit(
        "runtime.py 是库，直接运行没有意义。\n"
        "自检请跑： python _selftest_runtime.py\n"
        "服务请跑： python server.py --help"
    )
