"""纯 Python 自检：块分配器 / 调度器 / 负载 / 指标。

不需要 torch、不需要 GPU。跑法：

    python _selftest.py            # 全部
    python _selftest.py -v         # 打印每步事件

覆盖的是最容易出错、也最难在 GPU 上看出来的部分：
  · 块不守恒 / 重复释放 / refcount 泄漏
  · 抢占后重算的 KV 是否与"从没被抢占过"逐 token 一致
  · chunked prefill 的预算是否真的没超
  · 前缀命中是否真的省了 prefill token
  · CoW 是否只在共享块上发生、且拷贝次数对得上
"""

from __future__ import annotations

import sys
import traceback

from blocks import BlockAllocator, OutOfBlocks
from scheduler import Rejected, Request, Scheduler
from stats import Dist, Histogram, Metrics, RateMeter, percentile
from workload import LengthDist, WorkloadSpec, generate, load_lengths, summary

VERBOSE = "-v" in sys.argv
FAILS: list[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        FAILS.append(msg)
        print(f"  [FAIL] {msg}")


def head(title: str) -> None:
    print(f"\n=== {title} ===")


# ---------------------------------------------------------------------------
class FakeEngine:
    """把每一次 KV 写入都记下来，并检查"写入位置 == 当前 KV 长度"。

    这条断言能在纯 CPU 上抓住 p5 里那个 `index_copy_` 越界同类的 bug
    （块表算小了、位置算错了、重算没归零）。
    """

    def __init__(self, vocab: int = 1000) -> None:
        self.vocab = vocab
        self.kv: dict[int, list[int]] = {}
        self.writes: list[tuple[int, int, int]] = []
        self.copies: list[tuple[int, int]] = []
        self.n_prefill_calls = 0
        self.n_decode_calls = 0
        self.max_batch = 0

    def _bump(self, tok: int) -> int:
        return (tok * 31 + 7) % self.vocab

    def _room(self, blocks: list[int], need_tokens: int, bs: int) -> None:
        need_blocks = (need_tokens + bs - 1) // bs
        assert len(blocks) >= need_blocks, (
            f"块表只有 {len(blocks)} 块，装不下 {need_tokens} token（要 {need_blocks} 块）"
        )

    def prefill(self, rid: int, tokens: list[int], start: int, blocks: list[int]) -> int | None:
        self.n_prefill_calls += 1
        bs = _BS[0]
        self._room(blocks, start + len(tokens), bs)
        kv = self.kv.setdefault(rid, [])
        if start == 0:
            kv.clear()                      # 重算：从零开始
        assert start == len(kv), f"rid={rid} prefill 起点 {start} != KV 长度 {len(kv)}"
        for i, t in enumerate(tokens):
            self.writes.append((rid, start + i, t))
        kv.extend(tokens)
        return self._bump(tokens[-1]) if tokens else None

    def prefill_rows(self, rids: list[int], chunks: list[list[int]],
                     starts: list[int],
                     blocks_list: list[list[int]]) -> dict[int, int | None]:
        """批量 prefill 的假实现：逐行走同一个 `prefill`，KV 记录仍可核对。"""
        out: dict[int, int | None] = {}
        for rid, chunk, start, blocks in zip(rids, chunks, starts, blocks_list):
            out[rid] = self.prefill(rid, chunk, start, blocks)
        return out

    def decode(self, rids: list[int], toks: list[int], poss: list[int],
               blocks_list: list[list[int]]) -> dict[int, int]:
        self.n_decode_calls += 1
        self.max_batch = max(self.max_batch, len(rids))
        out: dict[int, int] = {}
        for rid, tok, pos, blocks in zip(rids, toks, poss, blocks_list):
            self._room(blocks, pos + 1, _BS[0])
            kv = self.kv.setdefault(rid, [])
            assert pos == len(kv), f"rid={rid} decode 写位置 {pos} != KV 长度 {len(kv)}"
            self.writes.append((rid, pos, tok))
            kv.append(tok)
            out[rid] = self._bump(tok)
        return out

    def copy_block(self, src: int, dst: int) -> None:
        self.copies.append((src, dst))

    def adopt_prefix(self, rid: int, tokens: list[int]) -> None:
        """模拟"前缀 KV 已经在共享块里"：把这段 token 记进这个 rid。"""
        self.kv[rid] = list(tokens)

    def drop(self, rid: int) -> None:
        self.kv.pop(rid, None)


_BS = [16]          # block_size 传进 FakeEngine（模块级，避免每个方法都传）


def run_all(reqs: list[Request], alloc: BlockAllocator, engine: FakeEngine,
            **sched_kw) -> tuple[Scheduler, list[int]]:
    """跑到没有活跃请求为止。返回 (调度器, 每步 prefill token 数)。"""
    _BS[0] = alloc.block_size
    s = Scheduler(alloc, **sched_kw)
    for r in reqs:
        s.submit(r, now=0.0)
    prefill_hist: list[int] = []
    t = 0.0
    guard = 0
    idle = 0
    while s.n_active > 0:
        plan = s.step(engine, now=t)
        prefill_hist.append(plan.prefill_tokens)
        for src, dst in s.drain_copies():
            engine.copy_block(src, dst)
        s.check_invariants()
        if VERBOSE:
            for ev in s.take_events():
                print(f"    t={t:.0f} {ev}")
        s.take_events()
        idle = idle + 1 if plan.is_empty() else 0
        if idle >= 3:
            raise AssertionError(
                f"连续 {idle} 步没有任何推进：排队 {s.n_waiting}、在跑 {s.n_running}、"
                f"空闲块 {alloc.free_blocks}（大概率是容量死锁）"
            )
        t += 1.0
        guard += 1
        if guard > 20000:
            raise AssertionError(f"跑了 {guard} 步还没结束（死循环）")
    return s, prefill_hist


def mk(rid: int, plen: int, new: int, tok0: int = 1) -> Request:
    return Request(rid=rid, prompt=[(tok0 + i) % 997 + 1 for i in range(plen)],
                   max_new=new, arrival=float(rid))


# ---------------------------------------------------------------------------
def test_blocks() -> None:
    head("块分配器")
    a = BlockAllocator(num_blocks=8, block_size=4)
    check(a.free_blocks == 8, "初始应为 8 个空闲块")
    b = a.alloc(3)
    check(len(b) == 3 and a.free_blocks == 5, "alloc(3) 后应剩 5 块")
    a.incref(b)
    check(a.refcount[b[0]] == 2, "incref 后 refcount 应为 2")
    released = a.dec_ref(b)
    check(released == [], "还有持有者时不该释放")
    released = a.dec_ref(b)
    check(len(released) == 3 and a.free_blocks == 8, "最后一个持有者释放后应回池")

    # 一次要不到就一个都不要
    try:
        a.alloc(99)
        check(False, "alloc(99) 应当抛 OutOfBlocks")
    except OutOfBlocks:
        check(a.free_blocks == 8, "分配失败不该改变空闲块数")

    # CoW
    a2 = BlockAllocator(num_blocks=4, block_size=4)
    blk = a2.alloc(1)[0]
    same, copied = a2.cow(blk)
    check(same == blk and not copied, "独占块的 cow 应原地写")
    a2.incref([blk])
    new, copied = a2.cow(blk)
    check(new != blk and copied, "共享块的 cow 应给新块且要求拷贝")
    check(a2.refcount[blk] == 2, "cow 不替调用方 dec_ref（拷贝成功后才减）")

    # 前缀缓存
    a3 = BlockAllocator(num_blocks=16, block_size=4)
    tokens = list(range(1, 13))          # 3 个满块
    blocks = a3.alloc(3)
    n = a3.commit_prefix(tokens, blocks)
    check(n == 3, f"应登记 3 个块，实际 {n}")
    hit_tokens, hit_blocks = a3.match_prefix(tokens + [99])
    check(hit_tokens == 12 and len(hit_blocks) == 3, f"应命中 12 token，实际 {hit_tokens}")
    check(all(a3.refcount[b] >= 2 for b in hit_blocks), "命中的块应 incref")
    # 不满一个块的部分不该被登记
    a3.commit_prefix(tokens + [7, 8], blocks)
    hit2, _ = a3.match_prefix(tokens + [7, 8])
    check(hit2 == 12, f"尾巴块不该被缓存命中，实际 {hit2}")
    a3.check_invariants()

    print(f"  {a.describe()}")
    print("  OK")


def test_basic_schedule() -> None:
    head("基本调度（无抢占）")
    alloc = BlockAllocator(num_blocks=64, block_size=16)
    eng = FakeEngine()
    reqs = [mk(1, 40, 8), mk(2, 100, 5), mk(3, 17, 12), mk(4, 1, 3)]
    s, hist = run_all(reqs, alloc, eng, max_running=4, max_prefill_tokens=64,
                      prefix_cache=False)
    check(len(s.finished) == 4, f"应全部完成，实际 {len(s.finished)}")
    check(not s.failed, f"不该有失败：{[r.fail_reason for r in s.failed]}")
    for r in reqs:
        check(len(r.out_tokens) == r.max_new,
              f"rid={r.rid} 应生成 {r.max_new} 个，实际 {len(r.out_tokens)}")
        # KV 里存的是 prompt + 已喂进去的生成 token；最后一个生成出来的还没喂
        check(len(eng.kv.get(r.rid, [])) == len(r.prompt) + r.max_new - 1,
              f"rid={r.rid} KV 长度应为 prompt+max_new-1，"
              f"实际 {len(eng.kv.get(r.rid, []))}")
    check(alloc.used_blocks == 0, f"全部完成后应释放所有块，实际用了 {alloc.used_blocks}")
    print(f"  步数 {s.n_steps} · decode 批次最大 {eng.max_batch} · {alloc.describe()}")
    print("  OK")


def test_chunked_budget() -> None:
    head("chunked prefill 预算")
    alloc = BlockAllocator(num_blocks=128, block_size=16)
    eng = FakeEngine()
    reqs = [mk(1, 500, 4), mk(2, 300, 4)]
    s, hist = run_all(reqs, alloc, eng, max_running=2, max_prefill_tokens=64,
                      prefix_cache=False)
    check(max(hist) <= 64, f"单步 prefill 不该超过 64，实际最大 {max(hist)}")
    check(sum(1 for h in hist if h > 0) >= 10, "长 prompt 应被切成多步")
    check(len(s.finished) == 2, "两条都应完成")
    print(f"  prefill 序列 {hist[:14]}…（共 {len(hist)} 步）")
    print("  OK")


def test_prefix_cache() -> None:
    head("前缀缓存")
    shared = [7] * 64

    # 必须"先跑完一条、再来第二条"才可能命中：同时准入时缓存还没登记
    alloc = BlockAllocator(num_blocks=64, block_size=16)
    eng = FakeEngine()
    _BS[0] = alloc.block_size
    s = Scheduler(alloc, max_running=2, max_prefill_tokens=512, prefix_cache=True)
    r1 = Request(rid=1, prompt=shared + [11, 12], max_new=3, arrival=0.0)
    s.submit(r1, now=0.0)
    t = 0.0
    while r1.state != "done" and t < 200:
        s.step(eng, now=t)
        for src, dst in s.drain_copies():
            eng.copy_block(src, dst)
        s.check_invariants()
        t += 1.0
    check(r1.state == "done", "第一条应先跑完")

    r2 = Request(rid=2, prompt=shared + [21, 22], max_new=3, arrival=t)
    s.submit(r2, now=t)
    while r2.state != "done" and t < 200:
        s.step(eng, now=t)
        for src, dst in s.drain_copies():
            eng.copy_block(src, dst)
        s.check_invariants()
        t += 1.0
    check(r2.prefix_hit >= 64, f"第二条应命中至少 64 token，实际 {r2.prefix_hit}")
    check(s.n_prefix_hit_tokens >= 64, "累计命中数应 >= 64")
    # 命中 64 token 后，第二条只需 prefill 剩下的 2 个 token
    check(r2.num_computed >= 64, f"KV 长度应含命中的前缀，实际 {r2.num_computed}")

    # 对照组：关掉缓存
    alloc2 = BlockAllocator(num_blocks=64, block_size=16)
    eng2 = FakeEngine()
    s2 = Scheduler(alloc2, max_running=2, max_prefill_tokens=512, prefix_cache=False)
    r1b = Request(rid=11, prompt=shared + [11, 12], max_new=3, arrival=0.0)
    s2.submit(r1b, now=0.0)
    t2 = 0.0
    while r1b.state != "done" and t2 < 200:
        s2.step(eng2, now=t2)
        t2 += 1.0
    r2b = Request(rid=12, prompt=shared + [21, 22], max_new=3, arrival=t2)
    s2.submit(r2b, now=t2)
    while r2b.state != "done" and t2 < 200:
        s2.step(eng2, now=t2)
        t2 += 1.0
    check(s2.n_prefix_hit_tokens == 0, "关闭后不该有命中")
    check(r2b.prefix_hit == 0, "关闭后第二条不该命中")
    print(f"  开缓存 命中 {r2.prefix_hit} token；关缓存 命中 {r2b.prefix_hit}")
    print("  OK")


def test_preempt_recompute() -> None:
    head("抢占 + 重算（与不抢占的结果逐 token 对比）")
    # 先跑一遍"块够用"的参考
    reqs_ref = [mk(i, 60, 6) for i in range(1, 5)]
    alloc_ref = BlockAllocator(num_blocks=64, block_size=16)
    eng_ref = FakeEngine()
    run_all(reqs_ref, alloc_ref, eng_ref, max_running=4, max_prefill_tokens=512,
            prefix_cache=False)

    # 再跑一遍"块不够"，强制抢占：4 条各需 5 块（60+6=66 token），池只有 8 块
    reqs = [mk(i, 60, 6) for i in range(1, 5)]
    alloc = BlockAllocator(num_blocks=8, block_size=16)
    eng = FakeEngine()
    s, _ = run_all(reqs, alloc, eng, max_running=4, max_prefill_tokens=512,
                   prefix_cache=False)
    check(s.n_preempt > 0, f"应当发生抢占，实际 {s.n_preempt}")
    check(len(s.finished) == 4, f"应全部完成，实际完成 {len(s.finished)}、"
                                f"失败 {len(s.failed)}")
    for a, b in zip(reqs_ref, reqs):
        check(a.out_tokens == b.out_tokens,
              f"rid={b.rid} 抢占后生成的 token 与参考不一致\n"
              f"    参考 {a.out_tokens}\n    实际 {b.out_tokens}")
    check(alloc.used_blocks == 0, "结束后块应全部释放")
    print(f"  抢占 {s.n_preempt} 次 · 步数 {s.n_steps} · "
          f"最大重算 {max((r.n_preempt for r in reqs), default=0)} 次/请求")
    print("  OK")


def test_admission_control() -> None:
    head("准入控制")
    from workload import LengthDist as LD
    alloc = BlockAllocator(num_blocks=16, block_size=16)
    s = Scheduler(alloc, max_running=1, max_waiting=2, max_model_len=128)
    s.submit(mk(1, 10, 4))
    s.submit(mk(2, 10, 4))
    try:
        s.submit(mk(3, 10, 4))
        check(False, "队列满时应抛 Rejected")
    except Rejected:
        check(True, "")
    try:
        s.submit(Request(rid=4, prompt=[1] * 100, max_new=100))
        check(False, "超长应抛 Rejected")
    except Rejected:
        check(True, "")
    print(f"  {s.summary()}")
    print("  OK")


def test_cow_fork() -> None:
    head("CoW / fork")
    alloc = BlockAllocator(num_blocks=32, block_size=16)
    eng = FakeEngine()
    _BS[0] = alloc.block_size
    s = Scheduler(alloc, max_running=8, max_prefill_tokens=512, prefix_cache=False)
    r = mk(1, 40, 6)
    s.submit(r, now=0.0)
    s.step(eng, now=0.0)          # prefill + 第一个 token
    check(len(r.out_tokens) == 1, f"prefill 后应有 1 个 token，实际 {len(r.out_tokens)}")
    branches = s.fork(r, 3)
    check(len(branches) == 3, "应得到 3 个分支")
    check(all(alloc.refcount[b] >= 3 for b in r.blocks[:2]),
          "共享块的 refcount 应 >= 3")
    # FakeEngine 按 rid 存 KV；真实引擎里分支共享物理块（不需要拷），
    # 这里手工把父的 KV 灌进分支，等价于"共享同一份物理块"。
    for b in branches[1:]:
        eng.kv[b.rid] = list(eng.kv[r.rid])
    t = 1.0
    guard = 0
    while s.n_active > 0 and guard < 500:
        s.step(eng, now=t)
        for src, dst in s.drain_copies():
            eng.copy_block(src, dst)
        s.check_invariants()
        t += 1.0
        guard += 1
    check(alloc.stats.n_cow > 0, f"应发生 CoW，实际 {alloc.stats.n_cow}")
    check(len(s.finished) == 3, f"3 个分支都应完成，实际 {len(s.finished)}")
    check(len(eng.copies) > 0, "CoW 应请求过块拷贝")
    for b in branches:
        check(len(b.out_tokens) == b.max_new, f"rid={b.rid} 生成数不对")
    print(f"  CoW {alloc.stats.n_cow} 次 · 拷贝 {len(eng.copies)} 次 · "
          f"块 {alloc.describe()}")
    print("  OK")


def test_workload() -> None:
    head("负载生成")
    spec = WorkloadSpec(n_requests=200, qps=10.0, seed=7)
    a = generate(spec, vocab_size=100)
    b = generate(spec, vocab_size=100)
    check([r.prompt_ids for r in a] == [r.prompt_ids for r in b], "同 seed 必须可复现")
    times = [r.arrival for r in a]
    check(all(x <= y for x, y in zip(times, times[1:])), "到达时刻应单调不减")
    span = times[-1]
    check(abs(len(a) / span - 10.0) < 3.0, f"实际到达率 {len(a) / span:.2f} 偏离 10 太多")
    d = LengthDist(median=100, sigma=1.0, lo=8, hi=512)
    vals = [d.sample(__import__("random").Random(i)) for i in range(2000)]
    check(d.lo <= min(vals) and max(vals) <= d.hi, "采样应被裁剪在 [lo, hi]")
    med = sorted(vals)[len(vals) // 2]
    check(80 <= med <= 125, f"中位数应接近 100，实际 {med}")
    print("  " + summary(spec, a).replace("\n", "\n  "))
    print("  OK")


def test_stats() -> None:
    head("指标")
    check(percentile([1, 2, 3, 4], 50) == 2.5, "p50 线性插值应为 2.5")
    check(percentile([5], 99) == 5.0, "单样本 p99 应等于它自己")
    check(percentile([], 50) == 0.0, "空列表应返回 0")
    d = Dist()
    for i in range(1, 101):
        d.observe(i)
    s = d.summary()
    check(abs(s["p50"] - 50.5) < 1e-9, f"p50 应为 50.5，实际 {s['p50']}")
    check(abs(s["p99"] - 99.01) < 1e-6, f"p99 应为 99.01，实际 {s['p99']}")
    check(s["count"] == 100, "count 应等于观察次数")

    h = Histogram("t", "测试", buckets=(1, 5, 10))
    for v in (0.5, 3, 7, 100):
        h.observe(v)
    text = "\n".join(h.render())
    check("t_bucket{le=\"1\"} 1" in text, f"桶 1 的累计计数不对：\n{text}")
    check("t_bucket{le=\"5\"} 2" in text, "桶 5 的累计计数不对")
    check("t_bucket{le=\"+Inf\"} 4" in text, "无穷桶应等于总数")
    check("t_count 4" in text, "count 应为 4")

    m = RateMeter(window=1.0)
    for i in range(10):
        m.add(1.0, now=float(i) * 0.05)
    r = m.rate(now=0.5)
    check(9.0 < r < 21.0, f"速率应约 20/s，实际 {r:.2f}")

    met = Metrics()
    met.counter("c_total", "计数").inc(3)
    met.gauge("g", "仪表").set(1.5)
    met.histogram("h_ms", "直方图").observe(12.0)
    out = met.render()
    check("c_total 3" in out and "g 1.5" in out, "counter/gauge 渲染不对")
    check('h_ms_bucket{le="+Inf"} 1' in out, "直方图渲染不对")
    print(f"  {d.fmt()} · 渲染 {out.count(chr(10))} 行 Prometheus 文本")
    print("  OK")


def test_reject_path() -> None:
    head("块耗尽时的失败路径")
    alloc = BlockAllocator(num_blocks=2, block_size=16)
    eng = FakeEngine()
    reqs = [mk(1, 100, 4), mk(2, 100, 4)]
    s, _ = run_all(reqs, alloc, eng, max_running=8, max_prefill_tokens=512,
                   prefix_cache=False)
    total = len(s.finished) + len(s.failed)
    check(total == 2, f"每条请求都应有归宿，实际 {total}")
    check(alloc.used_blocks == 0, "失败后块应被释放")
    print(f"  完成 {len(s.finished)} / 失败 {len(s.failed)} · "
          f"失败原因 {[r.fail_reason for r in s.failed]}")
    print("  OK")


def test_admit_mode_wave() -> None:
    """波次准入：一波塞满、波内不补位。

    这条测试是为一个**真踩过的 bug** 加的：判断写在准入 while 里面时，
    每准入一条就 break，于是一波只跑 1 条（48 条请求跑了 1778 步，
    正常应该 172 步）。它不报错、只是慢，所以只有断言"一次准入多少条"能抓住。
    """
    head("波次准入（wave）")
    alloc = BlockAllocator(num_blocks=64, block_size=16)
    eng = FakeEngine()
    _BS[0] = alloc.block_size

    # ① 一波应一次塞满 max_running 条
    s = Scheduler(alloc, max_running=4, max_prefill_tokens=512,
                  prefix_cache=False, admit_mode="wave")
    for i in range(1, 7):
        s.submit(mk(i, 8, 2), now=0.0)
    s._admit(now=0.0)
    check(len(s.running) == 4, f"wave 一波应塞满 4 条，实际 {len(s.running)}")

    # ② 波内（running 非空）一条也不准入
    s._admit(now=0.0)
    check(len(s.running) == 4, f"波内不应再准入，实际 {len(s.running)}")

    # ③ 这一波跑完后，下一波再进来
    for _ in range(200):
        if s.n_active == 0:
            break
        s.step(eng, now=0.0)
    for _ in range(200):
        if s.n_active == 0:
            break
        s.step(eng, now=0.0)
    check(s.n_active == 0, f"6 条应全部跑完，实际还剩 {s.n_active}")
    check(len(s.finished) == 6, f"应完成 6 条，实际 {len(s.finished)}")

    # ④ continuous（默认）模式下，槽一空就补位，一次也塞满
    alloc2 = BlockAllocator(num_blocks=64, block_size=16)
    s2 = Scheduler(alloc2, max_running=4, max_prefill_tokens=512,
                   prefix_cache=False, admit_mode="continuous")
    for i in range(1, 7):
        s2.submit(mk(i, 8, 2), now=0.0)
    s2._admit(now=0.0)
    check(len(s2.running) == 4, f"continuous 一次也应塞满 4 条，实际 {len(s2.running)}")
    print("  OK")


# ---------------------------------------------------------------------------
def main() -> int:
    tests = [
        test_blocks, test_stats, test_workload, test_basic_schedule,
        test_chunked_budget, test_prefix_cache, test_preempt_recompute,
        test_admission_control, test_admit_mode_wave, test_cow_fork,
        test_reject_path,
    ]
    for t in tests:
        try:
            t()
        except Exception:
            FAILS.append(f"{t.__name__} 抛异常")
            traceback.print_exc()
    print("\n" + "=" * 60)
    if FAILS:
        print(f"FAILED：{len(FAILS)} 项")
        for f in FAILS:
            print(f"  - {f}")
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
