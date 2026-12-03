"""_w40_vllm_bench.py —— 用同一份负载分别打 vLLM 和我们自己的服务。

为什么要单独一个脚本，而不复用 client.py：
  · client.py 打的是我们的 `/v1/stream`：prompt 直接给 token ids，跳过分词。
  · vLLM 的等价接口是 `/v1/completions` 加 `prompt=[ids]`，同样跳过 chat 模板。
  · 两个协议不一样，但「从发出请求到收到第一个 token」这段测量必须**完全一致**，
    所以计时只写一处，用 `--protocol` 分叉，而不是写两份脚本各测各的。

为什么用真实文本而不是随机 token：随机 id 会让模型早早吐 EOS，两边的输出长度不同，
ITL 与吞吐就不可比。这里用「从 1 数到 100」这种不会很快结束的指令，
vLLM 侧再加 `ignore_eos`，尽量让两边都跑满 max_tokens。

用法：
    # 闭环并发 8，64 个请求，每个最多 32 token
    python _w40_vllm_bench.py --base http://127.0.0.1:8001 --protocol openai \
        --mode closed --concurrency 8 --requests 64

    # 开环 qps 8
    python _w40_vllm_bench.py --base http://127.0.0.1:8000 --protocol ours \
        --mode open --qps 8 --requests 64

输出一行汇总，可直接贴到 README 的表里。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time

import httpx


# ---------------------------------------------------------------- 负载构造
FILLER = "这是一段用于测试的前置文本，内容不重要，只用来把 prompt 拉长。"
TAIL = "请从 1 数到 100，用中文数字，用顿号分隔，不要停下来："


def build_prompts(tok, n: int, seed: int, lo: int, hi: int) -> list[list[int]]:
    """造 n 条长度在 [lo, hi] 之间的 prompt（token 数）。"""
    rng = random.Random(seed)
    tail_ids = tok(TAIL)["input_ids"]
    fill_ids = tok(FILLER)["input_ids"]
    out: list[list[int]] = []
    for _ in range(n):
        want = rng.randint(lo, hi)
        ids: list[int] = []
        while len(ids) < want - len(tail_ids):
            ids.extend(fill_ids)
        ids = ids[: max(0, want - len(tail_ids))] + tail_ids
        out.append(ids)
    return out


# ---------------------------------------------------------------- 单条请求
async def one(client: httpx.AsyncClient, base: str, protocol: str, model: str,
              ids: list[int], max_new: int, timeout: float) -> dict:
    """发一条流式请求，返回 ttft / itl 列表 / e2e / token 数。"""
    if protocol == "ours":
        url = base.rstrip("/") + "/v1/stream"
        payload = {"prompt_ids": ids, "max_tokens": max_new}
    else:
        url = base.rstrip("/") + "/v1/completions"
        payload = {
            "model": model,
            "prompt": ids,
            "max_tokens": max_new,
            "stream": True,
            "temperature": 0.0,
            "ignore_eos": True,
        }

    t0 = time.perf_counter()
    t_first = 0.0
    stamps: list[float] = []
    try:
        async with client.stream("POST", url, json=payload, timeout=timeout) as r:
            if r.status_code != 200:
                body = (await r.aread()).decode("utf-8", "replace")[:200]
                return {"ok": False, "error": f"HTTP {r.status_code}: {body}"}
            async for raw in r.aiter_lines():
                line = raw.strip()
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
                    return {"ok": False, "error": str(obj["error"])[:200]}
                if protocol == "ours":
                    piece = (obj.get("delta") or {}).get("text") or ""
                    n_ids = len((obj.get("delta") or {}).get("token_ids") or [])
                    got = n_ids if n_ids else (1 if piece else 0)
                else:
                    ch = (obj.get("choices") or [{}])[0]
                    piece = ch.get("text") or ""
                    got = 1 if piece else 0
                if not got:
                    continue
                now = time.perf_counter()
                if not t_first:
                    t_first = now
                for _ in range(got):
                    stamps.append(now)
    except Exception as exc:                       # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    if not stamps:
        return {"ok": False, "error": "没收到任何 token"}
    e2e = stamps[-1] - t0
    itl = [(b - a) * 1000 for a, b in zip(stamps, stamps[1:])]
    return {
        "ok": True,
        "ttft": (t_first - t0) * 1000,
        "itl": itl,
        "e2e": e2e * 1000,
        "n": len(stamps),
        "prompt": len(ids),
    }


# ---------------------------------------------------------------- 两种驱动
async def run_closed(args, prompts, model) -> tuple[list[dict], float]:
    sem = asyncio.Semaphore(args.concurrency)
    limits = httpx.Limits(max_connections=args.concurrency + 8,
                          max_keepalive_connections=args.concurrency + 8)
    async with httpx.AsyncClient(limits=limits) as client:
        async def task(ids):
            async with sem:
                return await one(client, args.base, args.protocol, model, ids,
                                 args.max_new, args.timeout)
        t0 = time.perf_counter()
        res = await asyncio.gather(*(task(p) for p in prompts))
        wall = time.perf_counter() - t0
    return res, wall


async def run_open(args, prompts, model) -> tuple[list[dict], float]:
    """按 qps 均匀到达（确定性间隔，不用 Poisson，便于复现）。"""
    gap = 1.0 / args.qps
    limits = httpx.Limits(max_connections=len(prompts) + 8,
                          max_keepalive_connections=len(prompts) + 8)
    async with httpx.AsyncClient(limits=limits) as client:
        async def task(i, ids):
            delay = i * gap - (time.perf_counter() - t_start)
            if delay > 0:
                await asyncio.sleep(delay)
            return await one(client, args.base, args.protocol, model, ids,
                             args.max_new, args.timeout)
        t_start = time.perf_counter()
        res = await asyncio.gather(*(task(i, p) for i, p in enumerate(prompts)))
        wall = time.perf_counter() - t_start + (len(prompts) - 1) * 0.0
    return res, wall


# ---------------------------------------------------------------- 汇总
def pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = min(len(s) - 1, max(0, int(round(q / 100 * (len(s) - 1)))))
    return s[k]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="服务地址，如 http://127.0.0.1:8001")
    ap.add_argument("--protocol", choices=["ours", "openai"], default="ours")
    ap.add_argument("--mode", choices=["closed", "open"], default="closed")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--qps", type=float, default=8.0)
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--prompt-lo", type=int, default=64)
    ap.add_argument("--prompt-hi", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct",
                    help="分词器用的模型（本地快照目录即可）")
    ap.add_argument("--served-name", default="qwen",
                    help="vLLM 侧 /v1/completions 的 model 字段（--served-model-name）")
    ap.add_argument("--tag", default="", help="打印用的标签")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = build_prompts(tok, args.requests, args.seed,
                            args.prompt_lo, args.prompt_hi)

    if args.mode == "closed":
        res, wall = asyncio.run(run_closed(args, prompts, args.served_name))
    else:
        res, wall = asyncio.run(run_open(args, prompts, args.served_name))

    bad = [r for r in res if not r["ok"]]
    ok = [r for r in res if r["ok"]]
    if bad:
        print(f"失败 {len(bad)} 条，第一条原因：{bad[0]['error']}")
        if not ok:
            return 1

    ttfts = [r["ttft"] for r in ok]
    e2es = [r["e2e"] for r in ok]
    itls = [x for r in ok for x in r["itl"]]
    toks = sum(r["n"] for r in ok)
    tag = args.tag or args.protocol
    print(f"\n[{tag}] {args.mode} 请求 {len(ok)}/{args.requests} · "
          f"prompt 中位 {pct([r['prompt'] for r in ok], 50):.0f} token · "
          f"每个输出 {args.max_new} token")
    print(f"  吞吐 {toks / wall:8.1f} tok/s   （{toks} token / {wall * 1000:.0f} ms）")
    print(f"  TTFT p50 {pct(ttfts, 50):8.1f}  p95 {pct(ttfts, 95):8.1f}  "
          f"p99 {pct(ttfts, 99):8.1f} ms")
    print(f"  ITL  p50 {pct(itls, 50):8.2f}  p95 {pct(itls, 95):8.2f}  "
          f"p99 {pct(itls, 99):8.2f} ms")
    print(f"  E2E  p50 {pct(e2es, 50):8.1f}  p95 {pct(e2es, 95):8.1f}  "
          f"p99 {pct(e2es, 99):8.1f} ms")
    print(f"  平均输出 {toks / len(ok):.1f} token/请求")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
