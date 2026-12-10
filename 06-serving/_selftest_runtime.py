"""_selftest_runtime.py —— 用 FakeEngine 端到端测 `runtime.py`（不需要显卡）。

跑法：`python _selftest_runtime.py`
（纯标准库；Windows / WSL / CI 都能跑）

为什么值得单独写：`runtime.py` 里全是"谁先谁后"的时序逻辑（提交、准入、
流式取 token、取消、超时、记账），这些 bug 在 GPU 上表现为"偶尔多一个
token"或"块池慢慢泄漏"，极难定位。用假引擎把它们在 CPU 上钉死，GPU 侧
才只剩"张量算得对不对"这一个问题。
"""

from __future__ import annotations

import json

import protocol
from blocks import BlockAllocator
from runtime import Handle, RuntimeConfig, ServingRuntime

FAILS: list[str] = []


# ============================================================ 假引擎
class FakeEngine:
    """把每一次 KV 写入都记下来，并断言"写的位置 == 当前 KV 长度"。

    这条断言是整套测试里最值钱的一句：分页 KV 的绝大多数错位
    （off-by-one、块号算错、抢占后没清）都会在这里当场暴露。
    """

    def __init__(self, eos: int | None = None) -> None:
        self.kv: dict[int, list[int]] = {}
        self.writes: list[tuple[int, int, int]] = []   # (rid, pos, token)
        self.eos = eos
        self.n_prefill_calls = 0
        self.n_decode_calls = 0
        self.next_tok = 1000
        self.copies: list[tuple[int, int]] = []
        self.fail_next_prefill = False

    # -- 引擎接口 ------------------------------------------------------
    def prefill(self, rid: int, tokens: list[int], start: int, blocks: list[int]) -> int | None:
        """真引擎在 prefill 结束时会返回"最后一个位置 argmax"的 token。

        这是个容易被忽略的约定：**第一个生成 token 是 prefill 顺带吐出来的**，
        不是 decode 步吐出来的。所以 prefill 永远返回一个 token，
        由调度器决定要不要采纳（只有"上下文已填满且没有待喂 token"时才采纳，
        否则中间 chunk 会多采样一个）。
        """
        self.n_prefill_calls += 1
        if self.fail_next_prefill:
            self.fail_next_prefill = False
            raise RuntimeError("注入的 prefill 失败")
        kv = self.kv.setdefault(rid, [])
        assert start == len(kv), (
            f"rid={rid}: prefill 起点 {start} != 已有 KV 长度 {len(kv)}")
        for i, tok in enumerate(tokens):
            kv.append(tok)
            self.writes.append((rid, start + i, tok))
        return self.eos if self.eos is not None else 1000 + (start * 7 + rid) % 97

    def prefill_rows(self, rids: list[int], chunks: list[list[int]],
                     starts: list[int],
                     blocks_list: list[list[int]]) -> dict[int, int | None]:
        """批量 prefill 的假实现：逐行走同一个 `prefill`，记账口径不变。"""
        out: dict[int, int | None] = {}
        for rid, chunk, start, blocks in zip(rids, chunks, starts, blocks_list):
            out[rid] = self.prefill(rid, chunk, start, blocks)
        return out

    def decode(self, rids: list[int], toks: list[int], positions: list[int],
               blocks_list: list[list[int]]) -> dict[int, int]:
        self.n_decode_calls += 1
        out: dict[int, int] = {}
        for rid, tok, pos in zip(rids, toks, positions):
            kv = self.kv.setdefault(rid, [])
            assert pos == len(kv), (
                f"rid={rid}: decode 写位置 {pos} != KV 长度 {len(kv)}")
            kv.append(tok)
            self.writes.append((rid, pos, tok))
            # 用一个确定性的假"采样"：让不同 rid 走不同序列，便于交叉核对
            new = self.eos if self.eos is not None else 1000 + (pos * 7 + rid) % 97
            out[rid] = new
        return out

    def copy_block(self, src: int, dst: int) -> None:
        self.copies.append((src, dst))

    def adopt_prefix(self, rid: int, tokens: list[int]) -> None:
        self.kv[rid] = list(tokens)


# ============================================================ 断言工具
def check(cond: bool, msg: str) -> None:
    if not cond:
        FAILS.append(msg)
        print(f"  [FAIL] {msg}")


def head(title: str) -> None:
    print(f"\n=== {title} ===")


def mkruntime(engine, **kw) -> ServingRuntime:
    cfg = RuntimeConfig(**kw)
    return ServingRuntime(engine, cfg)


# ============================================================ 用例
def test_stream_basic() -> None:
    head("流式基本盘（顺序 / 计数 / finish_reason）")
    eng = FakeEngine()
    rt = mkruntime(eng, num_blocks=64, max_running=2, default_max_new=5)
    h = rt.submit([1, 2, 3], max_new=5)
    rt.run_until_idle()
    check(h.done, "应当结束")
    check(h.finish_reason == "max_new", f"finish_reason 应为 max_new，实际 {h.finish_reason}")
    check(len(h.tokens) == 5, f"应生成 5 个 token，实际 {len(h.tokens)}")
    check(h.ttft_ms > 0 and h.e2e_ms >= h.ttft_ms, "TTFT/e2e 应被记录")
    # 先取一遍（离线模式下没人取过），再取一次必须为空
    first, done1 = rt.wait_tokens(h, timeout=0.01)
    check(len(first) == 5 and done1, f"第一次取应拿到 5 个且 done，实际 {first}")
    rest, done = rt.wait_tokens(h, timeout=0.01)
    check(rest == [] and done, "重复取应为空且 done")
    snap = rt.snapshot()
    check(snap["tokens"] == 5, f"snapshot tokens 应为 5，实际 {snap['tokens']}")
    check(snap["kv"]["used"] == 0, "结束后块应全部归还")
    print(f"  {len(h.tokens)} token · TTFT {h.ttft_ms:.1f} ms · e2e {h.e2e_ms:.1f} ms")
    print("  OK")


def test_multiple_interleave() -> None:
    head("多请求交错（continuous batching）")
    eng = FakeEngine()
    rt = mkruntime(eng, num_blocks=128, max_running=4, max_prefill_tokens=8,
                   default_max_new=4)
    hs = [rt.submit([i] * 10, max_new=4) for i in range(3)]
    rt.run_until_idle()
    check(all(h.done for h in hs), "三条都应结束")
    check(all(len(h.tokens) == 4 for h in hs), "每条都应 4 个 token")
    # 交错意味着 decode 调用少于"逐条串行"的 3*4=12 次
    check(eng.n_decode_calls < 12,
          f"decode 调用 {eng.n_decode_calls} 应少于串行的 12 次（说明确实同批）")
    # 每条自己的 KV 序列应当唯一且递增
    for i, h in enumerate(hs):
        rid = h.rid
        poss = [p for (r, p, _) in eng.writes if r == rid]
        check(poss == list(range(len(poss))), f"rid={rid} 的写入位置应严格递增")
    print(f"  decode 调用 {eng.n_decode_calls} 次 / 3 条 × 4 token")
    print("  OK")


def test_eos() -> None:
    head("EOS 提前停止")
    eos = 7
    eng = FakeEngine(eos=eos)
    rt = mkruntime(eng, num_blocks=64, max_running=2, default_max_new=50,
                   eos_token=eos, include_eos=False)
    h = rt.submit([1, 2, 3], max_new=50)
    rt.run_until_idle()
    check(h.done, "应当结束")
    check(h.finish_reason == "eos", f"finish_reason 应为 eos，实际 {h.finish_reason}")
    check(h.tokens == [],
          f"include_eos=False 时 EOS 不该回给用户，第一条 token 就是 EOS，"
          f"所以应当为空；实际 {h.tokens}")
    # include_eos=True 时保留
    eng2 = FakeEngine(eos=eos)
    rt2 = mkruntime(eng2, num_blocks=64, max_running=2, default_max_new=50,
                    eos_token=eos, include_eos=True)
    h2 = rt2.submit([1, 2, 3], max_new=50)
    rt2.run_until_idle()
    check(bool(h2.tokens) and h2.tokens[-1] == eos, "include_eos=True 时最后一个应是 EOS")
    print(f"  include_eos=False → {h.tokens}；True → {h2.tokens}")
    print("  OK")


def test_cancel() -> None:
    head("取消（客户端断开）")
    eng = FakeEngine()
    rt = mkruntime(eng, num_blocks=32, max_running=2, default_max_new=100)
    h = rt.submit([1] * 32, max_new=100)
    rt.step_once()
    rt.step_once()
    check(rt.sched.n_running == 1, "取消前应在跑")
    ok = rt.cancel(h)
    check(ok, "cancel 应返回 True")
    check(h.done and h.cancelled, "句柄应标记 done+cancelled")
    check(h.finish_reason == "cancelled", f"理由应为 cancelled，实际 {h.finish_reason}")
    st = rt.alloc.refresh_stats()
    check(st.used_blocks == 0, f"取消后块应全部归还，实际占 {st.used_blocks}")
    # 再取消一次是幂等的
    check(rt.cancel(h) is False, "重复取消应返回 False")
    print(f"  取消后 used_blocks = {st.used_blocks}")
    print("  OK")


def test_reject_queue_full() -> None:
    head("队列满 → Rejected")
    eng = FakeEngine()
    rt = mkruntime(eng, num_blocks=32, max_running=1, max_waiting=2,
                   default_max_new=100)
    rt.submit([1] * 20, max_new=100)
    rt.step_once()                                     # 让它进入 running
    for _ in range(2):
        rt.submit([1] * 20, max_new=100)               # 塞满 waiting
    try:
        rt.submit([1] * 20, max_new=100)
        check(False, "第三次提交应被拒")
    except Exception as exc:                           # noqa: BLE001
        check("队列已满" in str(exc), f"拒绝理由不对：{exc}")
    snap = rt.snapshot()
    check(snap["rejected"] >= 1, "rejected 计数应 >= 1")
    print(f"  rejected = {snap['rejected']}")
    print("  OK")


def test_timeout() -> None:
    head("请求超时")
    eng = FakeEngine()
    rt = mkruntime(eng, num_blocks=32, max_running=1, default_max_new=1000,
                   request_timeout_s=0.0)   # 先关掉，手工造一条"很久以前提交的"
    h = rt.submit([1] * 8, max_new=1000)
    rt.sched.waiting[0].t_submit -= 999.0
    rt.cfg.request_timeout_s = 10.0
    rt.step_once()
    check(h.done, "超时应结束")
    check(h.finish_reason == "timeout", f"理由应为 timeout，实际 {h.finish_reason}")
    st = rt.alloc.refresh_stats()
    check(st.used_blocks == 0, "超时后块应归还")
    print(f"  finish_reason = {h.finish_reason}")
    print("  OK")


def test_prefix_cache_runtime() -> None:
    head("前缀缓存（运行时口径）")
    eng = FakeEngine()
    rt = mkruntime(eng, num_blocks=64, max_running=2, default_max_new=2,
                   prefix_cache=True)
    shared = [5] * 64
    h1 = rt.submit(shared + [11], max_new=2)
    rt.run_until_idle()
    check(h1.done, "第一条应完成")
    calls_before = eng.n_prefill_calls
    h2 = rt.submit(shared + [22], max_new=2)
    rt.run_until_idle()
    check(h2.done, "第二条应完成")
    check(rt.sched.n_prefix_hit_tokens >= 64,
          f"应命中 >= 64 token，实际 {rt.sched.n_prefix_hit_tokens}")
    check(eng.n_prefill_calls > calls_before, "命中后仍要为剩余 token 做 prefill")
    # 命中后 FK：第二条的 KV 里应当有 64 个共享 token + 1 个自己的 + 生成的
    check(len(eng.kv[h2.rid]) == 64 + 1 + 1,
          f"第二条 KV 长度异常：{len(eng.kv[h2.rid])}")
    print(f"  命中 {rt.sched.n_prefix_hit_tokens} token；第二条 KV {len(eng.kv[h2.rid])}")
    print("  OK")


def test_error_path() -> None:
    head("引擎异常 → 请求失败而不是卡死")
    eng = FakeEngine()
    rt = mkruntime(eng, num_blocks=32, max_running=1, default_max_new=4)
    rt.start()                       # 走线程路径，才能测到 _drive 的兜底
    try:
        eng.fail_next_prefill = True
        h = rt.submit([1] * 12, max_new=4)
        import time as _t
        t0 = _t.monotonic()
        while not h.done and _t.monotonic() - t0 < 2.0:
            _t.sleep(0.01)
        check(h.done, "注入异常后请求应被标记结束")
        check(bool(h.error), f"应带错误信息，实际 {h.error!r}")
    finally:
        rt.stop()
    print(f"  error = {h.error[:60]}…")
    print("  OK")


def test_metrics_text() -> None:
    head("Prometheus 文本")
    eng = FakeEngine()
    rt = mkruntime(eng, num_blocks=64, max_running=2, default_max_new=3)
    h = rt.submit([1, 2, 3], max_new=3)
    rt.run_until_idle()
    txt = rt.metrics_text()
    for name in ("serving_requests_total", "serving_running_requests",
                 "serving_kv_used_blocks", "serving_ttft_p50_seconds",
                 "serving_itl_p99_seconds", "serving_e2e_p99_seconds",
                 "serving_step_ms_bucket"):
        check(name in txt, f"指标文本里缺 {name}")
    # 每行要么是注释，要么是 "name{labels} value"
    bad = [ln for ln in txt.splitlines()
           if ln and not ln.startswith("#") and len(ln.split()) != 2]
    check(not bad, f"有 {len(bad)} 行格式不对：{bad[:2]}")
    snap = rt.snapshot()
    check(json.dumps(snap, ensure_ascii=False) is not None, "snapshot 应可序列化")
    print(f"  {len(txt.splitlines())} 行；checks 通过")
    print("  OK")


def test_sse_framing() -> None:
    head("SSE 分帧（逐字节）")
    frame = protocol.sse({"a": 1})
    check(frame == 'data: {"a": 1}\n\n', f"帧格式不对：{frame!r}")
    check(protocol.sse_text("[DONE]") == "data: [DONE]\n\n", "[DONE] 帧格式不对")
    c = protocol.chat_chunk("m", 3, 1700000000, text="你好")
    check(c["choices"][0]["delta"]["content"] == "你好", "chunk 里应能放中文")
    check(json.loads(protocol.sse(c)[6:]) == c, "sse 与 json 应互逆")
    check(protocol.sse_comment() == ": keepalive\n\n", "注释帧格式不对")
    check(protocol.to_openai_finish("max_new") == "length", "finish 映射不对")
    check(protocol.to_openai_finish("eos") == "stop", "finish 映射不对")
    e = protocol.error_body("boom", "queue_full", 7)
    check(e["error"]["code"] == "queue_full" and e["error"]["request_id"] == 7,
          "错误体字段不对")
    print("  OK")


def test_server_stream_loop() -> None:
    """回归：服务端流式循环必须拿到 token。

    这条测试是为了记住一个已经踩过的坑：`server.py` 原来写成
        rt.wait_tokens(h, 0.05)      # 返回值被丢掉
        new = h.take_new()           # 恒为空
    表现为 SSE 只发一帧 finish_reason、一个 token 都没有，
    而 /metrics 里步数照常涨（引擎在跑，只是没人把结果送出去）。
    """
    head("服务端流式循环（wait_tokens 的返回值就是 token）")
    eng = FakeEngine()
    rt = mkruntime(eng, num_blocks=64, max_running=2, default_max_new=5)
    h = rt.submit([1, 2, 3], max_new=5)
    rt.run_until_idle()

    got: list[int] = []
    while True:                       # 与 server.py 的 gen() 同构
        new, done = rt.wait_tokens(h, 0.05)
        got.extend(new)
        if done:
            break
    check(got == list(h.tokens), f"应收回全部 {len(h.tokens)} 个 token，实际 {got}")
    check(h.take_new() == [], "wait_tokens 之后再 take_new 必须为空（游标已到末尾）")
    print(f"  收回 {len(got)} token")
    print("  OK")


def test_server_nonstream_path() -> None:
    """回归：非流式路径必须拿到全部生成 token。

    这条顺便把 `wait_done` 的一个隐含契约钉住：它成功返回时**会把游标推到底**
    （`n_consumed = len(tokens)`），所以之后 `consumed_text_ids()` 等于全量。
    一开始我以为"非流式取不到 token"，看到这条断言才确认那是误判。
    """
    head("服务端非流式路径（wait_done 会把游标推到底）")
    eng = FakeEngine()
    rt = mkruntime(eng, num_blocks=64, max_running=2, default_max_new=5)
    h = rt.submit([1, 2, 3], max_new=5)
    rt.run_until_idle()
    rt.wait_done(h, 5.0)

    gen = h.generated_ids()
    check(len(gen) == 5, f"应拿到 5 个生成 token，实际 {gen}")
    check(h.consumed_text_ids() == list(h.tokens),
          "wait_done 之后游标应已到底，consumed_text_ids 等于全量")
    check(h.take_new() == [], "游标已到底，再取必须为空")
    print(f"  生成 {len(gen)} token")
    print("  OK")


def main() -> int:
    tests = [
        test_sse_framing,
        test_stream_basic,
        test_multiple_interleave,
        test_eos,
        test_cancel,
        test_reject_queue_full,
        test_timeout,
        test_prefix_cache_runtime,
        test_error_path,
        test_metrics_text,
        test_server_stream_loop,
        test_server_nonstream_path,
    ]
    for t in tests:
        try:
            t()
        except Exception as exc:                       # noqa: BLE001
            import traceback
            FAILS.append(f"{t.__name__} 抛异常: {type(exc).__name__}: {exc}")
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
