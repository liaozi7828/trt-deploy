"""块分配器：free list + 引用计数 + copy-on-write + 前缀缓存。

纯 Python，不依赖 torch —— 这样它的正确性可以在没有 GPU 的机器上用
`python _selftest.py` 直接验证。GPU 侧的引擎只负责"往这些块里写 KV"。

与 vLLM 的 BlockSpaceManager 对齐的部分：
  · 固定大小物理块（默认 16 token），逻辑块表把"逻辑块号 → 物理块号"解耦
  · 引用计数：一条前缀可以被多个请求同时持有，最后一个人释放才回池
  · 前缀缓存按**链式哈希**匹配，只登记写满的块（尾巴块永远私有）

刻意不做（README「与 vLLM 的差异」里写了原因）：
  · 不做真 swap（把 KV 换到 CPU）；抢占一律走 recompute，vLLM 对短序列也这么做
  · 不做显存碎片整理（物理块等长，本就没有外部碎片）
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field


class OutOfBlocks(RuntimeError):
    """物理块不够。调用方应当先释放/抢占，再重试。"""


# 链式哈希的起点。用固定常量保证同一次运行内可复现（跨进程不需要一致）。
_SEED = 0x5EED_1A7E


def _chain(prev: int, chunk: list[int]) -> int:
    """把 (上一块的哈希, 这一块的 token) 折成一个稳定的 64 位哈希。"""
    h = hashlib.blake2b(digest_size=8)
    h.update(prev.to_bytes(8, "little"))
    h.update(bytes(str(tuple(chunk)), "ascii"))
    return int.from_bytes(h.digest(), "little")


@dataclass
class AllocStats:
    num_blocks: int = 0
    block_size: int = 0
    used_blocks: int = 0
    peak_used_blocks: int = 0
    cached_blocks: int = 0          # 被前缀缓存登记、且仍在池里的块数
    shared_blocks: int = 0          # refcount > 1 的块数
    free_runs: int = 0              # 空闲块被切成的段数（理想是 1）
    n_alloc: int = 0
    n_free: int = 0
    n_cow: int = 0
    n_prefix_hit_blocks: int = 0    # 累计被前缀缓存命中、直接复用的块数
    n_oom: int = 0                  # OutOfBlocks 次数

    @property
    def used_ratio(self) -> float:
        return self.used_blocks / self.num_blocks if self.num_blocks else 0.0

    @property
    def kv_bytes(self) -> int:
        return self.used_blocks * self.block_size


class BlockAllocator:
    """物理块池。

    块的两种"占用"状态分开记：
      · `refcount[i] > 0` —— 有人在用
      · `refcount[i] == 0` —— 空闲，但可能还在 `cache` 里（可被命中复用）
    `cache` 里的块**不会**被 alloc 直接拿走：它们仍是空闲块，只是留了哈希索引。
    真正被命中时 incref 把它变回在用状态。
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks 必须 > 0，收到 {num_blocks}")
        if block_size <= 0:
            raise ValueError(f"block_size 必须 > 0，收到 {block_size}")
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.refcount = [0] * num_blocks
        self.cache: dict[int, int] = {}      # 链式哈希 → 物理块号
        self.block_hash: dict[int, int] = {}  # 物理块号 → 链式哈希（反查，用于失效）
        self._free: list[int] = list(range(num_blocks - 1, -1, -1))
        self._free_set: set[int] = set(self._free)
        self.stats = AllocStats(num_blocks=num_blocks, block_size=block_size)

    # ------------------------------------------------------------------ 基础
    def __len__(self) -> int:
        return self.num_blocks

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    @property
    def used_blocks(self) -> int:
        return self.num_blocks - len(self._free)

    def blocks_for(self, num_tokens: int) -> int:
        """容纳 num_tokens 个 token 需要几个块（向上取整）。"""
        return (num_tokens + self.block_size - 1) // self.block_size

    def can_alloc(self, n: int) -> bool:
        return len(self._free) >= n

    def alloc(self, n: int) -> list[int]:
        """一次拿 n 个块。要么全拿到，要么一个都不拿（不会留半截状态）。"""
        if n < 0:
            raise ValueError(f"n 不能为负，收到 {n}")
        if n == 0:
            return []
        if len(self._free) < n:
            self.stats.n_oom += 1
            raise OutOfBlocks(
                f"需要 {n} 个块，只剩 {len(self._free)} 个"
                f"（已用 {self.used_blocks}/{self.num_blocks}）"
            )
        out = [self._free.pop() for _ in range(n)]
        for b in out:
            self._free_set.discard(b)
            self.refcount[b] = 1
            # 关键一步：这块马上要被新内容覆盖，旧的前缀缓存索引必须立刻失效。
            # 忘了它就会在之后 match_prefix 时命中一块内容已经变了的"缓存"，
            # 拿过期 KV 去算 attention —— 数值全错、但程序不会报错。
            self.drop_prefix(b)
        self.stats.n_alloc += 1
        self.stats.used_blocks = self.used_blocks
        self.stats.peak_used_blocks = max(self.stats.peak_used_blocks, self.used_blocks)
        return out

    def incref(self, blocks: list[int]) -> None:
        """多一个持有者（前缀缓存命中、fork 共享）。

        注意：命中的块可能**还在空闲池里**（`refcount == 0` 但内容没被覆盖，
        所以前缀缓存仍然指向它）。这种情况下必须先从空闲池里摘掉，否则
        它会被 `alloc` 二次发出，两个请求写同一块物理内存。
        """
        for b in blocks:
            if not 0 <= b < self.num_blocks:
                raise IndexError(f"块号越界：{b}")
            if self.refcount[b] == 0:
                if b not in self._free_set:
                    raise RuntimeError(
                        f"块 {b} 的 refcount 为 0 但不在空闲池里，块池状态已损坏"
                    )
                self._free.remove(b)
                self._free_set.discard(b)
            self.refcount[b] += 1

    def dec_ref(self, blocks: list[int]) -> list[int]:
        """少一个持有者。返回真正回到空闲池的块号（调用方可以据此清 KV）。"""
        released: list[int] = []
        for b in blocks:
            if not 0 <= b < self.num_blocks:
                raise IndexError(f"块号越界：{b}")
            if self.refcount[b] <= 0:
                raise RuntimeError(f"块 {b} 的 refcount 已经是 0，重复释放")
            self.refcount[b] -= 1
            if self.refcount[b] == 0:
                self._free.append(b)
                self._free_set.add(b)
                self.stats.n_free += 1
                released.append(b)
        self.stats.used_blocks = self.used_blocks
        return released

    def free_all(self, blocks: list[int]) -> None:
        """把一个持有者的全部块还回去（调用方不再持有）。"""
        self.dec_ref(blocks)

    # ------------------------------------------------------- copy-on-write
    def needs_cow(self, block: int) -> bool:
        return self.refcount[block] > 1

    def cow(self, block: int) -> tuple[int, bool]:
        """写共享块之前调用。

        返回 `(可以写的块号, 是否需要调用方先拷贝内容)`。
          · refcount == 1：原地写，返回 (block, False)
          · refcount  > 1：新开一块，返回 (new_block, True)；调用方拷完内容后
            必须自己 `dec_ref([block])`（本函数不替它减，因为减的时机取决于
            拷贝是否成功 —— 失败时要回滚）
        """
        if not 0 <= block < self.num_blocks:
            raise IndexError(f"块号越界：{block}")
        if self.refcount[block] == 0:
            raise RuntimeError(f"块 {block} 是空闲的，不能 CoW")
        if self.refcount[block] == 1:
            return block, False
        new_block = self.alloc(1)[0]
        self.stats.n_cow += 1
        return new_block, True

    # ------------------------------------------------------------ 前缀缓存
    def match_prefix(self, tokens: list[int]) -> tuple[int, list[int]]:
        """匹配最长前缀。

        返回 `(命中的 token 数, 命中的物理块列表)`。命中的块已经 incref，
        调用方拥有这些引用，用完必须 `dec_ref`。

        只匹配**写满的块**：最后一个不满的块里可能有"还没写过的位置"，
        复用它会读到脏数据，而且接下来的写入位置会落在同一块上。
        """
        full = len(tokens) // self.block_size
        blocks: list[int] = []
        h = _SEED
        for i in range(full):
            h = _chain(h, tokens[i * self.block_size:(i + 1) * self.block_size])
            b = self.cache.get(h)
            if b is None:
                break
            if self.refcount[b] == 0:
                # 曾被登记但后来被释放又没被复用 —— 内容仍有效（我们不清理空闲块的
                # KV），所以可以命中。这是省一次 prefill 的机会，不是 bug。
                pass
            blocks.append(b)
        if not blocks:
            return 0, []
        self.incref(blocks)
        self.stats.n_prefix_hit_blocks += len(blocks)
        return len(blocks) * self.block_size, blocks

    def prefix_hash_state(self, tokens: list[int]) -> int:
        """前 `len(tokens)//block_size` 个写满块的滚动哈希。

        增量登记必须从"已经登记到哪儿"的哈希继续往后链，不能从 `_SEED` 重开：
        从 `_SEED` 只链后几块，算出来的哈希与 `match_prefix` 对同一前缀算出的
        哈希**不是同一个数**（等于把缓存键算错了），而且不同前缀还可能撞上。
        """
        h = _SEED
        bs = self.block_size
        for i in range(len(tokens) // bs):
            h = _chain(h, tokens[i * bs:(i + 1) * bs])
        return h

    def commit_prefix(self, tokens: list[int], blocks: list[int]) -> int:
        """把已经写满的块登记进前缀缓存，返回新登记的块数。

        只登记前面的 `len(tokens)//block_size` 个块；`blocks` 的长度必须 >= 这个数。
        """
        full = min(len(tokens) // self.block_size, len(blocks))
        h = _SEED
        n_new = 0
        for i in range(full):
            h = _chain(h, tokens[i * self.block_size:(i + 1) * self.block_size])
            b = blocks[i]
            if h in self.cache:
                continue
            self.drop_prefix(b)          # 一块只能挂一个哈希
            self.cache[h] = b
            self.block_hash[b] = h
            n_new += 1
        return n_new

    def commit_prefix_incremental(self, tokens: list[int], blocks: list[int],
                                  hash_state: int = 0,
                                  n_cached: int = 0) -> tuple[int, int]:
        """增量登记：只处理 `n_cached` 之后**新写满**的块，返回 `(新hash状态, 已登记块数)`。

        为什么要有增量版本：`commit_prefix` 只在请求**结束时**调用，于是"同时在跑
        的相同前缀请求"永远等不到别人写完——12 条共享 512 token 前缀的请求，命中
        长度为 0。vLLM 的做法是块一写满就进哈希表，所以后来者立刻能命中。

        代价：朴素实现每步都要从头算 `O(全文)` 个哈希（512 token 就是 32 个块，
        16 行并发时每步上千次哈希），在 Python 里能到毫秒级。所以把滚动哈希和
        已登记块数挂在请求上，每步只算**新增的那一两块**。
        """
        bs = self.block_size
        full = min(len(tokens) // bs, len(blocks))
        h = hash_state or _SEED
        for i in range(max(0, n_cached), full):
            h = _chain(h, tokens[i * bs:(i + 1) * bs])
            b = blocks[i]
            if h in self.cache:
                continue
            self.drop_prefix(b)          # 一块只能挂一个哈希
            self.cache[h] = b
            self.block_hash[b] = h
        return h, full

    def commit_prefix_segment(self, tokens: list[int], blocks: list[int],
                              first_block: int, hash_state: int = 0) -> tuple[int, int]:
        """增量登记的窄接口：`tokens` 只装第 `first_block` 块之后的**新增** token。

        与 `commit_prefix_incremental` 的区别只是入参：那个函数每步都要吃整段上下文，
        调用方为了拿到整段列表就得把 `prompt + out_tokens` 复制一遍 —— 每步、每条
        请求各一次，2048 token 的 64 条并发就是每步 13 万次 int 拷贝，纯 Python
        侧能吃掉几十毫秒（`_p92` 里小预算那几档的每步下限就是这么来的）。

        这里只从 `first_block * block_size` 开始切片，复制量正比于"这一步新写满了几块"，
        与上下文长度无关。返回 `(新 hash 状态, 已登记块数)`，语义与增量版一致。
        """
        bs = self.block_size
        full = min(first_block + len(tokens) // bs, len(blocks))
        h = hash_state or _SEED
        for i in range(max(0, first_block), full):
            off = (i - first_block) * bs
            h = _chain(h, tokens[off:off + bs])
            b = blocks[i]
            if h in self.cache:
                continue
            self.drop_prefix(b)          # 一块只能挂一个哈希
            self.cache[h] = b
            self.block_hash[b] = h
        return h, full

    def drop_prefix(self, block: int) -> None:
        """把一个块从缓存索引里摘掉（块要被覆盖写、或已有别的哈希在用它时）。"""
        h = self.block_hash.pop(block, None)
        if h is not None:
            self.cache.pop(h, None)

    # -------------------------------------------------------------- 统计
    def refresh_stats(self) -> AllocStats:
        s = self.stats
        s.used_blocks = self.used_blocks
        s.peak_used_blocks = max(s.peak_used_blocks, self.used_blocks)
        s.cached_blocks = len(self.cache)
        s.shared_blocks = sum(1 for c in self.refcount if c > 1)
        s.free_runs = self._count_free_runs()
        return s

    def _count_free_runs(self) -> int:
        runs, prev = 0, False
        for b in range(self.num_blocks):
            is_free = self.refcount[b] == 0
            if is_free and not prev:
                runs += 1
            prev = is_free
        return runs

    def check_invariants(self) -> None:
        """便宜的自检，测试和每 N 步都跑一次。"""
        assert len(self._free) == len(set(self._free)), "free list 里有重复块"
        assert set(self._free) == self._free_set, "free list 与 _free_set 不一致"
        for b in self._free:
            assert 0 <= b < self.num_blocks, f"free list 里块号越界：{b}"
            assert self.refcount[b] == 0, f"空闲块 {b} 的 refcount = {self.refcount[b]}"
        n_used = sum(1 for c in self.refcount if c > 0)
        assert n_used == self.used_blocks, (
            f"refcount 统计 {n_used} != used_blocks {self.used_blocks}"
        )
        assert n_used + len(self._free) == self.num_blocks, "块数不守恒"
        for h, b in self.cache.items():
            assert 0 <= b < self.num_blocks, f"cache 里块号越界：{b}"

    def describe(self) -> str:
        s = self.refresh_stats()
        return (
            f"块池 {s.used_blocks}/{s.num_blocks}（{s.used_ratio * 100:.1f}%，"
            f"峰值 {s.peak_used_blocks}）· 共享 {s.shared_blocks} · "
            f"缓存 {s.cached_blocks} · 空闲段 {s.free_runs} · "
            f"CoW {s.n_cow} · OOM {s.n_oom}"
        )


@dataclass
class BlockTable:
    """一个请求的逻辑块表。

    存在的原因：调度器只关心"这个请求占了几块、够不够写下一个 token"，
    不该散着算 `len(blocks) * block_size >= num_tokens` 这种式子。
    """

    blocks: list[int] = field(default_factory=list)
    block_size: int = 16

    @property
    def capacity(self) -> int:
        return len(self.blocks) * self.block_size

    def block_index(self, pos: int) -> tuple[int, int]:
        """token 位置 → (逻辑块号, 块内偏移)。"""
        return pos // self.block_size, pos % self.block_size

    def physical(self, pos: int) -> tuple[int, int]:
        i, off = self.block_index(pos)
        if i >= len(self.blocks):
            raise IndexError(
                f"位置 {pos} 需要第 {i} 块，但块表只有 {len(self.blocks)} 块"
            )
        return self.blocks[i], off
