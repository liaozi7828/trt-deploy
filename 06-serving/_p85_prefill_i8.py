"""int8 池的长上下文 prefill 为什么慢（`_p85_prefill_i8.py`）。

`_p82 --kv-dtype int8 --lengths 32752` 跑出 TTFT 0、ITL 0、墙钟 354 s（超时）——
fp16 同样条件 TTFT 4583.8 ms。这里把 prefill 拆成"单次 chunk"直接量，
分清是 ①每个 chunk 都慢 ②chunk 数失控 ③decode 一步慢。

跑法：~/.venvs/torch/bin/python _p85_prefill_i8.py --model "$M" --chunk 1024
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine import PagedEngine  # noqa: E402
import calib_text  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--length", type=int, default=32752)
    ap.add_argument("--num-blocks", type=int, default=4096)
    ap.add_argument("--kv-dtype", default="int8")
    args = ap.parse_args()

    eng = PagedEngine(args.model, num_blocks=args.num_blocks, block_size=16,
                      max_rows=4, kv_dtype=args.kv_dtype)
    if args.kv_dtype == "int8":
        eng.calibrate(eng.tokenizer(calib_text.CALIB_LONG)["input_ids"][:1024])
    prompt = list(range(1000, 1000 + args.length))
    per_row = -(-args.length // eng.block_size)
    blocks = list(range(per_row))

    marks = {4096, 8192, 16384, 32768}
    tok = None
    t_all = time.perf_counter()
    for start in range(0, args.length, args.chunk):
        chunk = prompt[start:start + args.chunk]
        t0 = time.perf_counter()
        tok = eng.prefill(0, chunk, start, blocks)
        dt = (time.perf_counter() - t0) * 1000
        if start < 2 * args.chunk or (start + args.chunk) in marks:
            print(f"[chunk] start={start:>6} {dt:>9.1f} ms", flush=True)
    total = (time.perf_counter() - t_all) * 1000
    print(f"[prefill] 全部 {args.length} token 共 {total:.0f} ms "
          f"({args.length / total * 1000:.0f} tok/s) 末 token={tok}", flush=True)

    t0 = time.perf_counter()
    assert tok is not None, "prefill 至少跑一个 chunk 才有 token"
    out = eng.decode([0], [tok], [args.length], [blocks])
    print(f"[decode] 一步 {1000 * (time.perf_counter() - t0):.1f} ms token={out}", flush=True)

    if not eng.graph_active:
        t0 = time.perf_counter()
        eng.capture(sizes=(1, 2, 4))
        print(f"[capture] {time.perf_counter() - t0:.1f} s", flush=True)
        blocks2 = list(range(per_row, 2 * per_row))
        tok2 = eng.prefill(0, prompt[:args.chunk], 0, blocks2)
        t0 = time.perf_counter()
        out = eng.decode([0], [tok2], [args.chunk], [blocks2])
        print(f"[decode+图] 一步 {1000 * (time.perf_counter() - t0):.1f} ms token={out}",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
