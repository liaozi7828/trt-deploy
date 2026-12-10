"""第二步：按 profile 的判定做 GPU 优化，并逐步量出每一步的收益。

profile（`_p0_profile.py`）给出的判定是：decode 一步有 ~5000 次 ATen 调用、
CPU 派发 18 ms，而整步 23 ms —— **启动/派发占主导**，所以第一把工具是 CUDA
Graph（把整步的 5000 条命令一次性重放）。

图上完以后还剩 10 ms 左右。这一段里 GPU 是真的在算，但 5000 个 kernel 之间
仍有间隙（每个约 1 µs），所以第二把工具是"把算子变少"：用 torch.compile 把
elementwise 链（RMSNorm、RoPE、SiLU-gate、残差加）融合掉，再捕获进图。

三个 arm 都在同一个进程、同一份输入上跑，最后拿 greedy 的 token 序列逐位对比
—— 优化不能改变结果，这一步比倍数更重要。

用法：
    python _p1_gpu_opt.py --model ~/.cache/.../snapshots/<hash>
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

OUT_DIR = Path(__file__).resolve().parent / "data"


def step_ms(eng, blocks: list[list[int]], toks: list[int], pos: int,
            rows: int, steps: int = 12) -> tuple[float, list[int]]:
    """连续 steps 步 decode：每步一次 sync，返回 (单步中位毫秒, 最后一步的 token)。"""
    rids = list(range(rows))
    out = eng.decode(rids, toks, [pos] * rows, blocks)
    torch.cuda.synchronize()
    ts = []
    for _ in range(steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = eng.decode(rids, toks, [pos] * rows, blocks)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
        toks = [out[r] for r in rids]
        pos += 1
    return statistics.median(ts), toks


def prepare(eng, ids: list[int], rows: int, steps: int) -> tuple[list[list[int]], list[int]]:
    need = (len(ids) + steps + eng.block_size) // eng.block_size + 1
    if need * rows > eng.num_blocks:
        raise SystemExit(f"块不够：{rows} × {need} > {eng.num_blocks}")
    blocks, toks = [], []
    for r in range(rows):
        bl = list(range(r * need, (r + 1) * need))
        toks.append(eng.prefill(r, ids, 0, bl))
        blocks.append(bl)
    return blocks, toks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--num-blocks", type=int, default=512)
    ap.add_argument("--out", default=str(OUT_DIR / "gpu_opt.json"))
    args = ap.parse_args()

    from engine import PagedEngine

    ids: list[int] = []
    results: dict[str, dict] = {}

    def build(compile_mode: str | None = None):
        eng = PagedEngine(args.model, num_blocks=args.num_blocks,
                          block_size=16, max_rows=args.rows)
        nonlocal ids
        if not ids:
            ids = eng.tokenizer("请用一句话介绍你自己。")["input_ids"]
        if compile_mode:
            # torch.compile 返回的是 OptimizedModule（可调用包装），静态类型里
            # PagedEngine.model 声明为 transformers 的模型，所以这里必须单点 ignore。
            eng.model = torch.compile(  # pyright: ignore[reportAttributeAccessIssue]
                eng.model, mode=compile_mode, dynamic=False, fullgraph=False)
        return eng

    # ---- arm A：eager（未优化）----
    eng = build()
    blocks, toks = prepare(eng, ids, args.rows, args.steps)
    ms0, ref_tokens = step_ms(eng, blocks, toks, len(ids), args.rows, args.steps)
    results["eager"] = {"step_ms": round(ms0, 3), "tokens": ref_tokens}
    print(f"  eager            {ms0:7.3f} ms/步")

    # ---- arm B：同一引擎捕获图 ----
    eng.capture()
    graph_sizes = list(eng.graph_sizes)
    ms1, tok_graph = step_ms(eng, blocks, toks, len(ids), args.rows, args.steps)
    results["graph"] = {"step_ms": round(ms1, 3), "tokens": tok_graph,
                        "sizes": graph_sizes, "speedup": round(ms0 / ms1, 3)}
    print(f"  + CUDA Graph     {ms1:7.3f} ms/步  ({ms0 / ms1:.2f}×)")
    del eng
    torch.cuda.empty_cache()

    # ---- arm C：compile 融合 + 捕获图 ----
    try:
        eng2 = build(compile_mode="default")
        blocks2, toks2 = prepare(eng2, ids, args.rows, args.steps)
        # 先跑热，让 inductor 把整张图编完（首次编译是几十秒，不能算进测量）
        for _ in range(3):
            eng2.decode(list(range(args.rows)), toks2, [len(ids)] * args.rows, blocks2)
        torch.cuda.synchronize()
        eng2.capture()
        ms2, tok_compile = step_ms(eng2, blocks2, toks2, len(ids), args.rows, args.steps)
        results["graph+compile"] = {
            "step_ms": round(ms2, 3),
            "tokens": tok_compile,
            "speedup": round(ms0 / ms2, 3),
            "tokens_match_eager": tok_compile == ref_tokens,
        }
        print(f"  + compile + 图   {ms2:7.3f} ms/步  ({ms0 / ms2:.2f}×)"
              f"  token 与 eager 一致：{tok_compile == ref_tokens}")
    except Exception as exc:                        # noqa: BLE001
        results["graph+compile"] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"  + compile + 图   失败：{type(exc).__name__}: {exc}")

    results["eager"]["tokens"] = ref_tokens
    results["graph"]["tokens_match_eager"] = tok_graph == ref_tokens
    print(f"  图与 eager 的 token 一致：{tok_graph == ref_tokens}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": args.model,
        "rows": args.rows,
        "prompt_len": len(ids),
        "device": torch.cuda.get_device_name(0),
        "results": results,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"结果写入 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
