"""client.py —— 压测客户端（HTTP + SSE，清单第 2 项的一半）。

为什么单独写一个而不是用 `wrk`/`ab`：**它们不会读 SSE**，测不到 TTFT（首 token
延迟）。而 TTFT 是这个系统最该看的指标 —— 流式接口的体验几乎全由它决定。

两条路径：
  · `--open-loop`：按 Poisson 到达率发请求（真实流量形状，会暴露排队）
  · `--closed-loop`：固定并发数，一个回来再发下一个（最简单的能力上限）

依赖 `httpx`（异步 + 流式）。
    python client.py --url http://127.0.0.1:8000 --qps 8 --requests 64
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import sys
import time

import httpx

import workload
from stats import percentile


async def _one(client: httpx.AsyncClient, url: str, prompt_ids: list[int],
               max_new: int, timeout: float) -> dict:
    """发一个流式请求，记录 TTFT / ITL / 端到端。"""
    t0 = time.perf_counter()
    t_first = 0.0
    tok_times: list[float] = []
    n_tokens = 0
    text_len = 0
    payload = {"prompt_ids": prompt_ids, "max_tokens": max_new}
    try:
        async with client.stream("POST", url.rstrip("/") + "/v1/stream",
                                 json=payload, timeout=timeout) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", "replace")[:200]
                return {"ok": False, "error": f"HTTP {resp.status_code}: {body}"}
            async for raw in resp.aiter_lines():
                line = raw.strip()
                if not line or line.startswith(":"):
                    continue                      # SSE 注释（keepalive）
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if "error" in obj:
                    return {"ok": False, "error": obj["error"].get("message", "")}
                now = time.perf_counter()
                delta = obj.get("delta") or {}
                ids = delta.get("token_ids") or []
                if ids:
                    if not t_first:
                        t_first = now
                    tok_times.append(now)
                    n_tokens += len(ids)
                    text_len += len(delta.get("text") or "")
    except Exception as exc:                       # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    t_end = time.perf_counter()
    itls = [b - a for a, b in zip(tok_times, tok_times[1:])]
    return {"ok": True, "ttft_ms": (t_first - t0) * 1000 if t_first else 0.0,
            "e2e_ms": (t_end - t0) * 1000, "n_tokens": n_tokens,
            "itl_ms": (statistics.median(itls) * 1000 if itls else 0.0),
            "chars": text_len, "done": bool(t_first)}


async def _closed_loop(args, prompts: list[list[int]]) -> list[dict]:
    sem = asyncio.Semaphore(args.concurrency)
    out: list[dict] = []
    url = args.url

    async with httpx.AsyncClient(limits=httpx.Limits(
            max_connections=args.concurrency + 8)) as client:
        async def worker(i: int):
            async with sem:
                r = await _one(client, url, prompts[i % len(prompts)],
                               args.max_new, args.timeout)
                r["i"] = i
                out.append(r)

        await asyncio.gather(*(worker(i) for i in range(args.requests)))
    return out


async def _open_loop(args, prompts: list[list[int]]) -> list[dict]:
    """开环：按 **Poisson 到达时刻** 发请求，发出去就不管它跑完没有。

    ⚠️ 这里曾经有两个 bug，测出来的 TTFT 全是假的（1583 ms，而服务端自己
       报的是 53 ms）：
       ① `due = t_start + i*0.0 + gap`——到达时刻**没有累加**，每条都落在
          `t_start + Exp(1/qps)` 上，于是 32 条请求在 1 秒内糊成一坨，开环变
          突发，排队当然爆炸。正确写法是累加：`due += Exp(1/qps)`。
       ② 连接池只给了 `concurrency + 8` 条连接，而在途请求可以远多于
          `concurrency`，多出来的请求卡在**客户端**等连接，TTFT 里混进了
          客户端排队——这也是"客户端 TTFT ≫ 服务端 TTFT"的第二个来源。
          开环模式必须允许 `requests` 条并发连接。
    """
    rng = random.Random(args.seed)
    out: list[dict] = []
    url = args.url
    tasks: list[asyncio.Task] = []

    async with httpx.AsyncClient(limits=httpx.Limits(
            max_connections=args.requests + 8)) as client:
        async def fire(i: int):
            r = await _one(client, url, prompts[i % len(prompts)],
                           args.max_new, args.timeout)
            r["i"] = i
            out.append(r)

        t_start = time.perf_counter()
        due = t_start
        for i in range(args.requests):
            gap = rng.expovariate(args.qps) if args.qps > 0 else 0.0
            due += gap                       # ← 累加，才是真正的到达序列
            now = time.perf_counter()
            if due > now:
                await asyncio.sleep(due - now)
            tasks.append(asyncio.create_task(fire(i)))
        if tasks:
            await asyncio.gather(*tasks)
        wall = time.perf_counter() - t_start
    for r in out:
        r["_wall_s"] = wall
    return out


def _report(rows: list[dict], wall_s: float, args) -> int:
    ok = [r for r in rows if r.get("ok")]
    bad = [r for r in rows if not r.get("ok")]
    ttft = sorted(r["ttft_ms"] for r in ok if r["ttft_ms"] > 0)
    itl = sorted(r["itl_ms"] for r in ok if r["itl_ms"] > 0)
    e2e = sorted(r["e2e_ms"] for r in ok)
    toks = sum(r["n_tokens"] for r in ok)
    print(f"\n=== {args.mode} · qps={args.qps} · concurrency={args.concurrency} "
          f"· requests={args.requests}")
    print(f"成功 {len(ok)} / 失败 {len(bad)} · 墙钟 {wall_s:.3f} s · "
          f"总 token {toks} · 吞吐 {toks / wall_s:.1f} tok/s")
    if ok:
        print(f"TTFT  p50 {percentile(ttft, 50):8.2f}  p95 {percentile(ttft, 95):8.2f}  "
              f"p99 {percentile(ttft, 99):8.2f} ms")
        print(f"ITL   p50 {percentile(itl, 50):8.2f}  p95 {percentile(itl, 95):8.2f}  "
              f"p99 {percentile(itl, 99):8.2f} ms")
        print(f"E2E   p50 {percentile(e2e, 50):8.2f}  p95 {percentile(e2e, 95):8.2f}  "
              f"p99 {percentile(e2e, 99):8.2f} ms")
    for r in bad[:5]:
        print(f"  ✗ req {r.get('i')}: {r.get('error')}")
    if len(bad) > 5:
        print(f"  ... 另有 {len(bad) - 5} 个失败")
    return 0 if not bad else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="LLM serving 压测客户端（会读 SSE）")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--mode", choices=("open", "closed"), default="closed",
                    help="open = Poisson 到达（开环）；closed = 固定并发（闭环）")
    # 与 run_bench.py 保持同一套写法：两个快捷开关，免得记 --mode 的值
    ap.add_argument("--open-loop", dest="open_loop", action="store_true",
                    help="等价于 --mode open")
    ap.add_argument("--closed-loop", dest="closed_loop", action="store_true",
                    help="等价于 --mode closed（默认）")
    ap.add_argument("--requests", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--qps", type=float, default=4.0, help="open 模式下的到达率")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--dataset", default="", help="jsonl，每行 {'prompt_ids':[...]}")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.open_loop:
        args.mode = "open"
    if args.closed_loop:
        args.mode = "closed"

    if args.dataset:
        prompts = []
        with open(args.dataset, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    prompts.append(json.loads(line)["prompt_ids"])
        if not prompts:
            print("数据集为空", file=sys.stderr)
            return 2
    else:
        # 没有真实 tokenizer 时用"伪 token id"：只为了压测，不追求语义
        rng = random.Random(args.seed)
        prompts = [[rng.randrange(1000, 20000) for _ in range(args.prompt_len)]
                   for _ in range(8)]
    print(f"准备 {len(prompts)} 条 prompt（长度 {args.prompt_len}）× "
          f"{args.requests} 请求")
    t0 = time.perf_counter()
    rows = asyncio.run(_open_loop(args, prompts) if args.mode == "open"
                       else _closed_loop(args, prompts))
    wall = time.perf_counter() - t0
    return _report(rows, wall, args)


if __name__ == "__main__":                          # pragma: no cover
    raise SystemExit(main())
