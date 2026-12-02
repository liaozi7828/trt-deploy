"""protocol.py —— HTTP 协议层的纯函数（不含框架依赖）。

单独抽出来的理由：SSE 分帧、OpenAI 兼容的 chunk 形状、错误体形状，这些
全是**字符串层面的约定**，一旦写错（少了空行、`data:` 后少空格、`[DONE]`
位置不对）客户端就会一直挂着等。放进纯函数里就能在没装 FastAPI 的机器上
逐字节断言 —— `_selftest_runtime.py` 就是这么测的。

OpenAI 兼容的最小形状（只实现被广泛用到的字段，其余不假装支持）：

    data: {"id":"cmpl-3","object":"chat.completion.chunk","created":1700000000,
           "model":"qwen2.5-0.5b","choices":[{"index":0,"delta":{"content":"你好"},
           "finish_reason":null}]}
    <空行>
    ...
    data: [DONE]
    <空行>
"""

from __future__ import annotations

import itertools
import json
from typing import Any

_rid_counter = itertools.count(1)


def new_rid() -> int:
    """请求 id（单调递增）。用它而不是 uuid：日志里能排序、能肉眼对账。"""
    return next(_rid_counter)


SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    # 关掉 nginx 的缓冲，否则流式会被攒成一坨再吐（线上最常见的"假流式"）
    "X-Accel-Buffering": "no",
    "Content-Type": "text/event-stream; charset=utf-8",
}


def sse(payload) -> str:
    """把任意可 JSON 化的对象封成一帧 SSE（含结尾空行）。"""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def sse_text(text: str) -> str:
    """原样发送一行 `data:`（用于 `[DONE]` 这种非 JSON 载荷）。"""
    return f"data: {text}\n\n"


def sse_comment(text: str = "keepalive") -> str:
    """SSE 注释帧：客户端会忽略，但能防止中间的代理把空闲连接掐掉。"""
    return f": {text}\n\n"


def chunk_id(rid: int) -> str:
    return f"cmpl-{rid}"


def chat_chunk(model: str, rid: int, created: int, text: str = "",
               finish_reason: str | None = None) -> dict:
    """一个流式 chunk。`text` 为空时是"只带 finish_reason"的收尾帧。"""
    return {
        "id": chunk_id(rid),
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {"content": text} if text else {},
            "finish_reason": finish_reason,
        }],
    }


def chat_response(model: str, rid: int, created: int, text: str,
                  prompt_tokens: int, completion_tokens: int,
                  finish_reason: str, timings: dict | None = None) -> dict:
    """非流式响应。token 数直接报"我们数的"，不是猜的。

    `timings` 是本实现额外加的字段（vLLM 也这么干）：`ttft_ms` / `e2e_ms` /
    `itl_ms` / `queue_ms`。OpenAI 的客户端会忽略不认识的字段，所以不破坏兼容；
    而压测时需要它——否则只能去 `/metrics` 里看聚合值，拿不到单条请求的数。
    """
    body = {
        "id": chunk_id(rid),
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    if timings:
        body["timings"] = timings
    return body


def error_body(message: str, code: str = "bad_request", rid: int | None = None) -> dict:
    # 显式标成 dict[str, Any]：`body["error"]` 里既有 str 也有 int（request_id），
    # 让推断出来的 `dict[str, dict[str, str]]` 去装 int 会被类型检查拦下。
    body: dict[str, Any] = {"error": {"message": message, "type": "invalid_request_error",
                                      "code": code}}
    if rid is not None:
        body["error"]["request_id"] = rid
    return body


# finish_reason 的两套叫法：内部（sched）用 max_new/eos，OpenAI 用 length/stop。
# 单独放一个映射表，免得两处各写一遍 if。
_FINISH_MAP = {
    "max_new": "length",
    "eos": "stop",
    "cancelled": "stop",
    "timeout": "stop",
    "failed": "error",
}


def to_openai_finish(reason: str) -> str:
    return _FINISH_MAP.get(reason, "stop")
