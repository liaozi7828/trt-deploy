"""调度器：准入、chunked prefill、continuous batching、抢占（recompute）、CoW。

纯 Python：它只决定"这一步谁跑、往哪几个块写"，真正的 KV 读写交给 engine。
所以抢占、块增长、前缀复用这些最容易出错的地方，不需要显卡就能测 ——
`_selftest.py` 里的 FakeEngine 会把每一次写入的 (rid, pos) 都记下来核对。

一条请求的状态机：

    waiting --admit--> running --(prefill 填满 + 生成够 max_new)--> done
       ^                 |
       |                 +--(KV 不够，被抢占)--> waiting（KV 丢弃，下次重算）

KV 长度与 token 数的关系（这条约定是 vLLM 的，容易搞错，单独写清楚）：
  · `num_computed` = **已经喂进模型、写进 KV 的 token 数**
  · 每步喂 1 个 token、KV 长 1、吐 1 个新 token
  · 所以"已生成 token 数" = `len(out_tokens)`，其中最后一个**还没进 KV**，
    叫 `pending`；它在下一次 decode 时被喂进去
  · 不变式：`len(out_tokens) - (num_computed - len(prompt)) ∈ {0, 1}`

抢占只做 recompute（丢 KV、回队列、下次重算 prompt+已生成）。不做 swap：
把 KV 搬回 CPU 需要额外 offload 通路，vLLM 对短序列也默认 recompute。
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

from blocks import BlockAllocator


class Rejected(RuntimeError):
    """队列满 / 超长，直接拒绝（HTTP 侧翻译成 429 或 400）。"""


@dataclass
class Request:
    rid: int
    prompt: list[int]
    max_new: int
    arrival: float = 0.0
    priority: int = 0
    # ---- 运行时状态 ----
    state: str = "waiting"           # waiting | running | done | failed
    blocks: list[int] = field(default_factory=list)
    num_computed: int = 0            # 已写进 KV 的 token 数
    out_tokens: list[int] = field(default_factory=list)
    t_submit: float = 0.0
    t_admit: float = 0.0
    t_first: float = 0.0
    t_done: float = 0.0
    n_preempt: int = 0
    prefix_hit: int = 0
    prefix_hash: int = 0             # 前缀缓存的滚动哈希（到 n_cached_blocks 为止）
    n_cached_blocks: int = 0         # 已经登记进缓存、并且已写满的块数
    pending_cow: bool = False
    fail_reason: str = ""
    finish_reason: str = ""          # max_new | eos | cancelled | timeout
    cancelled: bool = False

    # ---- 派生量 ---------------------------------------------------------
    @property
    def pending(self) -> int | None:
        """已经生成、但还没喂进 KV 的那个 token。"""
        fed_generated = self.num_computed - len(self.prompt)
        if fed_generated < 0:
            return None
        return self.out_tokens[fed_generated] if fed_generated < len(self.out_tokens) else None

    @property
    def context_len(self) -> int:
        """需要进 KV 的 token 数（prompt + 已生成里除 pending 之外的部分）。"""
        return len(self.prompt) + len(self.out_tokens) - (1 if self.pending is not None else 0)

    @property
    def fed_tokens(self) -> list[int]:
        """按顺序应当喂进去的 token（用于重算时拼上下文）。"""
        return (self.prompt + self.out_tokens)[: self.context_len]

    @property
    def prompt_done(self) -> bool:
        return self.num_computed >= len(self.prompt)

    @property
    def done(self) -> bool:
        return self.state in ("done", "failed")

    def ttft_ms(self) -> float:
        return (self.t_first - self.t_submit) * 1000.0 if self.t_first else 0.0

    def e2e_ms(self) -> float:
        return (self.t_done - self.t_submit) * 1000.0 if self.t_done else 0.0

    def check_invariants(self) -> None:
        assert self.num_computed >= 0, f"rid={self.rid}: num_computed 为负"
        assert self.num_computed <= self.context_len, (
            f"rid={self.rid}: KV 长 {self.num_computed} 超过上下文 {self.context_len}"
        )
        if self.num_computed >= len(self.prompt):
            fed_gen = self.num_computed - len(self.prompt)
            assert len(self.out_tokens) - fed_gen in (0, 1), (
                f"rid={self.rid}: 生成 {len(self.out_tokens)} 个、已喂 {fed_gen} 个，"
                f"差额不该是 {len(self.out_tokens) - fed_gen}"
            )
        assert len(self.out_tokens) <= self.max_new, (
            f"rid={self.rid}: 生成 {len(self.out_tokens)} 超过 max_new {self.max_new}"
        )


@dataclass
class StepPlan:
    """一步的执行计划。engine 照着跑即可。"""

    prefills: list[tuple[Request, int, int]] = field(default_factory=list)
    decodes: list[Request] = field(default_factory=list)

    @property
    def prefill_tokens(self) -> int:
        return sum(e - s for _, s, e in self.prefills)

    def is_empty(self) -> bool:
        return not self.prefills and not self.decodes


class Scheduler:
    def __init__(
        self,
        alloc: BlockAllocator,
        max_running: int = 32,
        max_waiting: int = 1024,
        max_prefill_tokens: int = 512,
        max_prefill_batch: int = 16,
        prefill_chunk: int = 0,
        max_model_len: int = 4096,
        policy: str = "fcfs",
        prefix_cache: bool = True,
        eos_token: int | None = None,
        admit_mode: str = "continuous",
    ) -> None:
        if max_running <= 0:
            raise ValueError(f"max_running 必须 > 0，收到 {max_running}")
        if max_prefill_tokens <= 0:
            raise ValueError(f"max_prefill_tokens 必须 > 0，收到 {max_prefill_tokens}")
        if max_prefill_batch <= 0:
            raise ValueError(f"max_prefill_batch 必须 > 0，收到 {max_prefill_batch}")
        if prefill_chunk < 0:
            raise ValueError(f"prefill_chunk 必须 >= 0（0 = 不做公平切片），收到 {prefill_chunk}")
        if policy not in ("fcfs", "short_first"):
            raise ValueError(f"policy 只支持 fcfs / short_first，收到 {policy}")
        if admit_mode not in ("continuous", "wave"):
            raise ValueError(
                f"admit_mode 只支持 continuous / wave，收到 {admit_mode}")
        self.alloc = alloc
        self.bs = alloc.block_size
        self.max_running = max_running
        self.max_waiting = max_waiting
        self.max_prefill_tokens = max_prefill_tokens
        self.max_prefill_batch = max_prefill_batch
        # `prefill_chunk` = 每条请求每步最多吃多少 token（见 step() 里的注释）
        self.prefill_chunk = prefill_chunk
        self.max_model_len = max_model_len
        self.policy = policy
        self.prefix_cache = prefix_cache
        self.eos_token = eos_token
        # `wave` 是**对照组**，不是推荐配置：只在"当前没有任何请求在跑"时准入，
        # 于是负载被切成一个个波次（静态批处理）。它存在的唯一理由是给
        # continuous batching 一个同进程、同调度器、只差一个判断的基线 ——
        # 拿"我们开/关"的差去跟别人的绝对值比是没有意义的。
        self.admit_mode = admit_mode

        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.finished: list[Request] = []
        self.failed: list[Request] = []

        self.n_rejected = 0
        self.n_preempt = 0
        self.n_steps = 0
        self.n_prefix_hit_tokens = 0
        self._pending_copies: list[tuple[int, int]] = []
        self._events: list[str] = []
        self._clone_seq = 0

    # ------------------------------------------------------------------ 计数
    @property
    def n_waiting(self) -> int:
        return len(self.waiting)

    @property
    def n_running(self) -> int:
        return len(self.running)

    @property
    def n_active(self) -> int:
        return len(self.waiting) + len(self.running)

    # -------------------------------------------------------------- 提交/拒绝
    def submit(self, req: Request, now: float | None = None) -> None:
        req.t_submit = time.perf_counter() if now is None else now
        if req.max_new <= 0:
            raise Rejected(f"rid={req.rid}: max_new 必须 > 0")
        if not req.prompt:
            raise Rejected(f"rid={req.rid}: prompt 不能为空")
        if len(req.prompt) + req.max_new > self.max_model_len:
            raise Rejected(
                f"rid={req.rid}: prompt {len(req.prompt)} + max_new {req.max_new} "
                f"> max_model_len {self.max_model_len}"
            )
        if self.n_waiting >= self.max_waiting:
            self.n_rejected += 1
            raise Rejected(f"rid={req.rid}: 队列已满（{self.max_waiting}）")
        self.waiting.append(req)

    # ------------------------------------------------------------------ 准入
    def _admit(self, now: float, engine=None) -> None:
        """准入。

        **不为准入而抢占**：只有在"没有正在跑的请求"时才可能腾不出块，而那时
        抢占也腾不出东西（抢占的对象就是正在跑的）。vLLM 也是这个顺序——
        运行中的请求优先，新请求排队等块。为准入而抢占会导致"抢占 A 来准入 B、
        B 又被 A 抢占回来"的抖动，一步也推进不了。
        """
        # 波次模式：一波没跑完就一个也不放进来。
        #
        # 这个判断必须在 while **外面**。第一版放在 while 里面，效果是
        # "每准入一个就 break"，于是一波只跑 1 条：实测 48 条请求用了 1778 步
        # （正常 172 步），吞吐掉到 88 tok/s，而我自己先把它当成"波次本来就慢"。
        # 教训：对照组写错时，它的数字看上去仍然"像个合理的坏结果"。
        if self.admit_mode == "wave" and self.running:
            return
        while self.waiting and len(self.running) < self.max_running:
            req = self._peek_next()
            assert req is not None
            blocks, hit, err = self._claim_blocks(req)
            if blocks is None:
                if err != "oom":
                    self.waiting.remove(req)
                    req.state = "failed"
                    req.fail_reason = err
                    req.t_done = now
                    self.failed.append(req)
                    self.n_rejected += 1
                    self._events.append(f"拒绝 rid={req.rid}: {err}")
                    continue
                break          # 等块：让正在跑的请求先推进
            self.waiting.remove(req)
            req.blocks = blocks
            req.num_computed = hit
            req.prefix_hit = hit
            req.state = "running"
            req.t_admit = now
            # 命中部分的块已经在缓存里登记过了：把增量登记的游标也推到那里，
            # 否则下一步会把这几块重新哈希一遍（结果一样，纯浪费）。
            req.n_cached_blocks = hit // self.bs
            req.prefix_hash = self.alloc.prefix_hash_state(req.prompt[:hit]) if hit else 0
            self.running.append(req)
            if hit:
                # 真实引擎里这是 no-op（前缀 KV 已经在那些共享块里），
                # 但测试引擎需要知道"这段 KV 已经存在"，所以留一个钩子。
                adopt = getattr(engine, "adopt_prefix", None)
                if adopt is not None:
                    adopt(req.rid, req.prompt[:hit])
                self.n_prefix_hit_tokens += hit
                self._events.append(f"准入 rid={req.rid}（前缀命中 {hit}）")
            else:
                self._events.append(f"准入 rid={req.rid}（{len(req.prompt)} token）")

    def _peek_next(self) -> Request | None:
        if not self.waiting:
            return None
        if self.policy == "fcfs":
            return self.waiting[0]
        return min(self.waiting, key=lambda r: (len(r.prompt), r.arrival))

    def _fed_slice(self, req: Request, start: int, end: int) -> list[int]:
        """等价于 `req.fed_tokens[start:end]`，但只复制这一段。

        `fed_tokens` 是 `(prompt + out_tokens)[:context_len]`，直接切片会先把整段
        拼出来；每步对每条在跑请求都拼一次，长上下文并发时是纯 Python 的固定开销。
        """
        p = req.prompt
        n = len(p)
        if end <= n:
            return p[start:end]
        if start >= n:
            return req.out_tokens[start - n:end - n]
        return p[start:] + req.out_tokens[:end - n]

    def _claim_blocks(self, req: Request) -> tuple[list[int] | None, int, str]:
        """给新请求准备块表：先试前缀缓存，再按 prompt 长度要块。"""
        prompt_blocks = self.alloc.blocks_for(len(req.prompt))
        if prompt_blocks > self.alloc.num_blocks:
            return None, 0, (
                f"prompt 需要 {prompt_blocks} 块 > 整个块池 {self.alloc.num_blocks} 块"
            )
        hit_tokens, hit_blocks = 0, []
        if self.prefix_cache:
            hit_tokens, hit_blocks = self.alloc.match_prefix(req.prompt)
            if hit_tokens % self.bs != 0:      # 防御：命中必须块对齐
                self.alloc.dec_ref(hit_blocks)
                raise AssertionError(f"前缀命中 {hit_tokens} 不是块对齐")
            # 前缀命中满整条 prompt 时，最后一个 token 的 logits 没算过。
            # 退回一个 token，让 prefill 再喂一次它（重量同一位置，值相同）。
            if hit_tokens == len(req.prompt):
                hit_tokens -= 1
        need = prompt_blocks - len(hit_blocks)
        if need < 0:
            need = 0
        if not self.alloc.can_alloc(need):
            if hit_blocks:
                self.alloc.dec_ref(hit_blocks)
            return None, 0, "oom"
        return list(hit_blocks) + self.alloc.alloc(need), hit_tokens, ""

    def _adopt_prefix(self, req: Request, engine) -> None:
        """给已准入、但一个 token 都还没喂的请求补一次前缀查表。

        为什么需要：`_claim_blocks` 只在准入那一刻查表。同一批请求同时到达时，
        第 1 步的 token 预算只够 prefill 前几条，共享前缀的块要到第 2 步才登记进
        缓存 —— 而其余请求那时早已准入、`num_computed` 还是 0。不补查的话它们会
        把整段共享前缀各算一遍：实测（`_p19_step_host.py`，48 条共享 192 token
        前缀）12 次 prefill 全是 4 行 × 256 token，prefill 占整段墙钟 54.6%，
        其中约 3/4 是重复算的共享前缀。
        """
        hit_tokens, hit_blocks = self.alloc.match_prefix(req.prompt)
        if hit_tokens % self.bs != 0:
            self.alloc.dec_ref(hit_blocks)
            raise AssertionError(f"前缀命中 {hit_tokens} 不是块对齐")
        if hit_tokens == len(req.prompt):
            # 最后一个 token 的 logits 没算过：回退一格让 prefill 再喂一次它，
            # 与 `_claim_blocks` 的处理保持一致。
            hit_tokens -= 1
        if hit_tokens <= 0:
            if hit_blocks:
                self.alloc.dec_ref(hit_blocks)
            return
        need = self.alloc.blocks_for(len(req.prompt)) - len(hit_blocks)
        if need > 0 and not self.alloc.can_alloc(need):
            self.alloc.dec_ref(hit_blocks)
            return
        self.alloc.dec_ref(req.blocks)
        req.blocks = list(hit_blocks) + (self.alloc.alloc(need) if need > 0 else [])
        req.num_computed = hit_tokens
        req.prefix_hit = hit_tokens
        req.n_cached_blocks = hit_tokens // self.bs
        req.prefix_hash = self.alloc.prefix_hash_state(req.prompt[:hit_tokens])
        self.n_prefix_hit_tokens += hit_tokens
        self._events.append(f"补命中 rid={req.rid}（前缀 {hit_tokens}）")
        adopt = getattr(engine, "adopt_prefix", None)
        if adopt is not None:
            adopt(req.rid, req.prompt[:hit_tokens])

    # ------------------------------------------------------------------ 抢占
    def _preempt_one(self, now: float, exclude: int, reason: str) -> bool:
        """抢一个正在跑的请求腾出块。选中：优先级最低；同优先级则最近准入。"""
        cands = [r for r in self.running if r.rid != exclude and r.blocks]
        if not cands:
            return False
        victim = max(cands, key=lambda r: (-r.priority, r.t_admit))
        self._release_blocks(victim)
        victim.state = "waiting"
        victim.num_computed = 0
        victim.n_preempt += 1
        self.n_preempt += 1
        if victim in self.running:
            self.running.remove(victim)
        self.waiting.appendleft(victim)
        self._events.append(
            f"抢占 rid={victim.rid}（{reason}，下次重算 {victim.context_len} token）"
        )
        return True

    def _release_blocks(self, req: Request) -> None:
        if req.blocks:
            self.alloc.dec_ref(req.blocks)
            req.blocks = []
        # 块被释放后，之前登记的"已缓存块"和滚动哈希都对不上号了（重算会写进
        # 新的物理块）。不清零的话，下次 commit 会接着旧索引往后算哈希 —— 算出来
        # 的哈希是"新块里的内容"的哈希，不会报错，但前缀缓存从此错位。
        req.n_cached_blocks = 0
        req.prefix_hash = 0

    # ------------------------------------------------------------------ 一步
    def step(self, engine, now: float | None = None) -> StepPlan:
        now = time.perf_counter() if now is None else now
        self._events = []
        self.n_steps += 1
        plan = StepPlan()

        self._admit(now, engine)
        if self.prefix_cache:
            # 准入那一刻缓存可能还是空的（同一批请求同时到达，谁都还没把块写满）。
            # 共享前缀的块在第 1 步之后就登记进去了，所以对"一个 token 都还没喂"
            # 的请求补查一次 —— 不补的话它们会把整段共享前缀重算一遍。
            for r in list(self.running):
                if r.state == "running" and r.num_computed == 0 and r.blocks:
                    self._adopt_prefix(r, engine)

        # 1) prefill：给上下文还没填满的请求切片
        #
        # `prefill_chunk` 决定预算怎么分给每条请求：
        #   0（默认）—— 老行为：排前面的请求把预算吃满。长 prompt 于是变成
        #        "一步只喂一条、一次 1024 token"，合批（prefill_rows）无处可用。
        #   >0      —— 每条最多吃 min(剩余, chunk)，预算在请求间轮转。同样的
        #        1024 token 预算就变成"16 行 × 64 token"一次前向：行多摊薄权重，
        #        每步的墙钟更短、decode 更频繁（ITL 更低）。这是 vLLM 里
        #        `enable_chunked_prefill` 那一档。
        # 两种切法总工作量相同，差别只在每步喂的"形状"。
        budget = min(self.max_prefill_tokens, sum(
            max(0, r.context_len - r.num_computed) for r in self.running))
        while budget > 0:
            progressed = False
            for r in list(self.running):
                if budget <= 0 or r.state != "running":
                    break
                remain = r.context_len - r.num_computed
                if remain <= 0:
                    continue
                take = min(remain, budget)
                if self.prefill_chunk > 0:
                    take = min(take, self.prefill_chunk)
                if not self._ensure_capacity(r, r.num_computed + take, now):
                    continue
                start = r.num_computed
                plan.prefills.append((r, start, start + take))
                r.num_computed += take          # 先记帐，执行时以它为准
                budget -= take
                progressed = True
            if not progressed:
                break

        # 2) decode：prompt 已喂完、且还有 pending token 的请求
        for r in list(self.running):
            if r.state != "running" or r.num_computed < len(r.prompt):
                continue
            if r.pending is None:
                continue                        # 还没有待喂的 token
            if not self._ensure_capacity(r, r.num_computed + 1, now):
                continue
            plan.decodes.append(r)

        # 3) 执行：prefill 先于 decode（prefill 决定新请求何时出第一个 token）
        #    同长度、连续的若干条合成一次 `engine.prefill_rows`：prefill 是算力
        #    受限的，一次前向读定的权重摊到多行上。不同长度不能合（位置张量
        #    必须是矩形），所以只把**等长**的连成一段。
        queued = [x for x in plan.prefills if x[0].state == "running"]
        limit = min(self.max_prefill_batch,
                    int(getattr(engine, "max_rows", self.max_prefill_batch)))
        i = 0
        while i < len(queued):
            req, s, e = queued[i]
            n = e - s
            j = i + 1
            while (j < len(queued) and j - i < limit
                   and queued[j][2] - queued[j][1] == n):
                j += 1
            group = queued[i:j]
            if len(group) == 1:
                toks = {req.rid: engine.prefill(req.rid, req.fed_tokens[s:e],
                                                s, req.blocks)}
            else:
                toks = engine.prefill_rows(
                    [g[0].rid for g in group],
                    [g[0].fed_tokens[g[1]:g[2]] for g in group],
                    [g[1] for g in group],
                    [g[0].blocks for g in group])
            for greq, _, _ in group:
                if greq.state != "running":     # 规划后被抢占了
                    continue
                tok = toks.get(greq.rid)
                # 只在"上下文填满 且 手上没有待喂 token"时采样。
                # 重算的请求 prefill 完还有 pending（之前生成过），它该走 decode，
                # 不能在这里多采一个 —— 否则 out_tokens 会多出一个、不变式当场破。
                if (tok is not None and greq.num_computed >= greq.context_len
                        and greq.pending is None):
                    self._on_token(greq, tok, now)
            i = j

        if plan.decodes:
            # 用 (请求, 待喂的 token) 成对收集：`pending` 是 `int | None`，
            # 在列表解析里写 `if r.pending is not None` 并不能让类型检查器
            # 相信后面那个 `int(r.pending)` 不是 None（两个解析是分开求值的）。
            # 显式循环里收窄是成立的，也顺便让"谁被喂了什么"一眼可见。
            live: list[tuple[Request, int]] = []
            for r in plan.decodes:
                if r.state == "running" and r.pending is not None:
                    live.append((r, r.pending))
            if live:
                out = engine.decode([r.rid for r, _ in live],
                                    [p for _, p in live],
                                    [r.num_computed for r, _ in live],
                                    [r.blocks for r, _ in live])
                for r, _ in live:
                    if r.rid not in out:
                        continue
                    r.num_computed += 1
                    self._on_token(r, out[r.rid], now)

        # 3.5) 块一写满就登记进前缀缓存（vLLM 的做法）。
        # 只在请求结束时登记的话，"同时在跑的相同前缀请求"永远互相看不见 ——
        # 12 条共享 512 token 前缀同时提交，命中长度是 0。
        # 只能登记**真的写进 KV 的**那部分：`fed_tokens` 是"应当喂进去的上下文"，
        # 一条还没开始 prefill 的请求它就已经是整条 prompt 了（context_len 不依赖
        # num_computed）。曾经直接拿它登记，等于把没写过的块挂进哈希表，下一条
        # 请求立刻"命中"这些空块 → num_computed 直接跳到 prompt 尾部、只补 1 个
        # token，整段 prefill 凭空消失（`_p93` 里 8512 个块全被登记、prefill 只剩
        # 1120 token 就是这个 bug）。
        if self.prefix_cache:
            for r in self.running:
                if not r.blocks:
                    continue
                n_written = min(r.num_computed, r.context_len)
                lo = r.n_cached_blocks * self.bs
                if n_written <= lo:
                    continue
                # 只切"这一步新写满的那几块"：整段 fed_tokens 每步复制一次的话，
                # 2048 token × 64 条并发 = 每步 13 万次 int 拷贝（见 blocks.py 的
                # commit_prefix_segment 注释）。
                seg = self._fed_slice(r, lo, n_written)
                r.prefix_hash, r.n_cached_blocks = self.alloc.commit_prefix_segment(
                    seg, r.blocks, r.n_cached_blocks, r.prefix_hash)

        # 4) 清理
        for r in list(self.running):
            if r.state != "running":
                self.running.remove(r)
        return plan

    # ---------------------------------------------------------------- 容量
    def _ensure_capacity(self, req: Request, need_tokens: int, now: float) -> bool:
        """保证块表能装下 need_tokens。不够就加块；加不到就抢占。"""
        # CoW 必须在任何写入之前处理，而不是只在"要加块"的时候：
        # 下一 token 可能落在"已有的共享块"里（fork 之后），那时块数不增长，
        # 但就地写会污染别的分支。
        self._maybe_cow(req)
        need_blocks = self.alloc.blocks_for(need_tokens)
        while len(req.blocks) < need_blocks:
            if self.alloc.can_alloc(1):
                req.blocks.extend(self.alloc.alloc(1))
                continue
            if self._preempt_one(now, exclude=req.rid, reason="块不够"):
                continue
            # 抢不到别人：把自己踢回队列（下次重算，代价是 prefill 重做）
            if req.blocks and len(self.running) > 1:
                self._release_blocks(req)
                req.num_computed = 0
                req.state = "waiting"
                req.n_preempt += 1
                self.n_preempt += 1
                self.running.remove(req)
                self.waiting.appendleft(req)
                self._events.append(f"自抢占 rid={req.rid}")
                return False
            req.state = "failed"
            req.fail_reason = "KV 不足且无法抢占"
            req.t_done = now
            self._release_blocks(req)
            self.failed.append(req)
            self._events.append(f"失败 rid={req.rid}: {req.fail_reason}")
            return False
        return True

    def _maybe_cow(self, req: Request) -> None:
        """下一个写入位置若落在共享块里，先换一块私有副本（fork 之后才会发生）。"""
        if not req.pending_cow:
            return
        idx = req.num_computed // self.bs
        if idx >= len(req.blocks):
            req.pending_cow = False
            return
        blk = req.blocks[idx]
        if not self.alloc.needs_cow(blk):
            req.pending_cow = False
            return
        new_blk, need_copy = self.alloc.cow(blk)
        if need_copy:
            self._pending_copies.append((blk, new_blk))
        self.alloc.dec_ref([blk])
        req.blocks[idx] = new_blk
        req.pending_cow = False

    def drain_copies(self) -> list[tuple[int, int]]:
        """engine 每步开头调用：把 CoW 需要复制的块拷完再算。"""
        out = list(self._pending_copies)
        self._pending_copies.clear()
        return out

    # ---------------------------------------------------------------- 生成
    def _on_token(self, req: Request, tok: int, now: float) -> None:
        if req.state != "running":
            return
        req.out_tokens.append(tok)
        if not req.t_first:
            req.t_first = now
        # EOS 与 max_new 都可能结束一条请求；EOS 先判（它通常更早到）。
        # 约定：EOS token 本身**保留**在 out_tokens 里（客户端要的话能拿到），
        # 由 runtime 按 `include_eos` 决定是否回给用户。
        if self.eos_token is not None and tok == self.eos_token:
            self._finish(req, now, reason="eos")
            return
        if len(req.out_tokens) >= req.max_new:
            self._finish(req, now, reason="max_new")

    def _finish(self, req: Request, now: float, reason: str = "max_new") -> None:
        req.state = "done"
        req.t_done = now
        req.finish_reason = reason
        if self.prefix_cache:
            self.alloc.commit_prefix(req.fed_tokens, req.blocks)
        self._release_blocks(req)
        if req not in self.finished:
            self.finished.append(req)

    def cancel(self, rid: int, now: float | None = None,
               reason: str = "cancelled") -> bool:
        """中止一条请求（客户端断开 / 超时）。

        三条路都要覆盖：还在排队（直接摘掉）、正在跑（归还块）、已结束（忽略）。
        返回 True 表示这次调用真的中止了它。
        """
        now = time.perf_counter() if now is None else now
        for q in (self.waiting, self.running):
            for r in list(q):
                if r.rid != rid:
                    continue
                if q is self.waiting:
                    self.waiting.remove(r)
                else:
                    self._release_blocks(r)
                    self.running.remove(r)
                r.state = "done"
                r.cancelled = True
                r.finish_reason = reason
                r.t_done = now
                if r not in self.finished:
                    self.finished.append(r)
                self._events.append(f"中止 rid={rid}（{reason}）")
                return True
        return False

    def reap_timeouts(self, now: float, timeout_s: float) -> int:
        """把超时的请求中止掉（排队超时也算，避免队列里堆死请求）。"""
        if timeout_s <= 0:
            return 0
        n = 0
        for r in list(self.waiting) + list(self.running):
            if now - r.t_submit > timeout_s:
                if self.cancel(r.rid, now, reason="timeout"):
                    n += 1
        return n

    # ---------------------------------------------------------------- fork
    def fork(self, req: Request, n: int) -> list[Request]:
        """把一条请求复制成 n 个分支（并行采样 / beam search），共享块 + CoW。"""
        if n <= 0:
            raise ValueError(f"n 必须 > 0，收到 {n}")
        if n == 1:
            return [req]
        out = [req]
        for _ in range(n - 1):
            self._clone_seq += 1
            clone = Request(
                rid=900_000 + self._clone_seq,
                prompt=list(req.prompt),
                max_new=req.max_new,
                arrival=req.arrival,
                priority=req.priority,
                state="running",
                blocks=list(req.blocks),
                num_computed=req.num_computed,
                out_tokens=list(req.out_tokens),
                t_submit=req.t_submit,
                t_admit=req.t_admit,
                pending_cow=True,
            )
            self.alloc.incref(clone.blocks)
            out.append(clone)
            self.running.append(clone)
        req.pending_cow = True
        return out

    # ---------------------------------------------------------------- 统计
    def take_events(self) -> list[str]:
        ev, self._events = self._events, []
        return ev

    def check_invariants(self) -> None:
        self.alloc.check_invariants()
        seen = set()
        for r in list(self.running) + list(self.waiting):
            assert r.rid not in seen, f"rid={r.rid} 同时在两个地方"
            seen.add(r.rid)
            r.check_invariants()
        total = len(self.running) + len(self.waiting) + len(self.finished) + len(self.failed)
        assert total >= 0

    def summary(self) -> str:
        return (
            f"完成 {len(self.finished)} / 失败 {len(self.failed)} / "
            f"排队 {self.n_waiting} / 在跑 {self.n_running} / 拒绝 {self.n_rejected} · "
            f"步数 {self.n_steps} · 抢占 {self.n_preempt} · "
            f"前缀命中 {self.n_prefix_hit_tokens} token\n"
            f"  {self.alloc.describe()}"
        )
