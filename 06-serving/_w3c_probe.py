"""_w3c_probe.py —— 逐条打印 TTFT/ITL/E2E 的探针（用来验证预热是否真的把首请求成本吃掉了）。

它不是压测工具（压测在 `client.py`）：只发少量**串行**请求，把每条的
`ttft_ms / e2e_ms / 生成 token 数` 打出来，观察第一条是否仍然异常慢。
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import httpx


def one(base: str, prompt: str, max_tokens: int, stream: bool) -> dict:
    body = {"model": "qwen", "max_tokens": max_tokens, "stream": stream,
            "messages": [{"role": "user", "content": prompt}]}
    t0 = time.perf_counter()
    if not stream:
        r = httpx.post(f"{base}/v1/chat/completions", json=body, timeout=120.0)
        r.raise_for_status()
        d = r.json()
        tm = d.get("timings") or {}
        return {"ttft_ms": tm.get("ttft_ms", -1.0), "e2e_ms": tm.get("e2e_ms", -1.0),
                "tokens": d["usage"]["completion_tokens"],
                "wall_ms": (time.perf_counter() - t0) * 1e3,
                "finish": d["choices"][0]["finish_reason"]}
    # 流式：自己量首帧时间，与服务器报的 ttft_ms 对照
    first = None
    chunks = 0
    with httpx.stream("POST", f"{base}/v1/chat/completions", json=body, timeout=120.0) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            delta = obj["choices"][0].get("delta") or {}
            if delta.get("content") is not None:
                chunks += 1
                if first is None:
                    first = (time.perf_counter() - t0) * 1e3
    return {"ttft_ms": first if first is not None else -1.0,
            "e2e_ms": (time.perf_counter() - t0) * 1e3,
            "tokens": chunks, "wall_ms": (time.perf_counter() - t0) * 1e3,
            "finish": "?"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=20)
    ap.add_argument("--prompt", default="你好")
    ap.add_argument("--stream", action="store_true")
    args = ap.parse_args()

    rows = []
    for i in range(args.n):
        try:
            r = one(args.base, args.prompt, args.max_tokens, args.stream)
        except Exception as exc:                       # noqa: BLE001
            print(f"#{i} 失败：{exc!r}")
            continue
        rows.append(r)
        print(f"#{i}  TTFT={r['ttft_ms']:7.1f}ms  E2E={r['e2e_ms']:7.1f}ms  "
              f"tokens={r['tokens']:3d}  finish={r['finish']}")
    if len(rows) >= 2:
        t = [r["ttft_ms"] for r in rows]
        print(f"\nTTFT 首条 {t[0]:.1f}ms，其余中位数 {statistics.median(t[1:]):.1f}ms"
              f"（首条/其余 = {t[0] / max(statistics.median(t[1:]), 1e-9):.2f}×）")
        print("判读：预热生效时这个比值应该接近 1；明显 > 1 说明首请求仍付了一次性开销。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
