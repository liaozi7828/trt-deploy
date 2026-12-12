"""消融：把 RoPE / RMSNorm / SiLU 分别换成空操作，看各自吃掉多少毫秒。

为什么必须消融而不是继续按 kernel 数推断：`_p30` 把一步拆成"GEMM 0.366 +
注意力 0.25 + 其余 0.62 ms/层"，那个"其余"是**减出来的**，里面混着
staging、尾巴和所有小算子。要动融合，得先知道最贵的是哪一个。

每种模式都要重新建引擎并重新捕获（图里记的是当时那串 kernel），
所以每个模式约 1 分钟。所有模式跑在同一个进程里、同一块卡上，
只比较彼此的相对值，不与历史数字比。

用法：
    python3 _p32_ablate.py --model "$M" --rows 256 --modes full,no_rope,no_norm,no_silu
"""
from __future__ import annotations

import argparse
import time

import torch


def bench(fn, iters: int = 15, warm: int = 5) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def patch_mode(mode: str) -> None:
    """在**编译之前**改掉算子，让 inductor 编出来的图里就没有它们。"""
    import transformers.models.qwen2.modeling_qwen2 as qw

    if mode == "no_rope":
        # 我们自己的 fwd 里是 `from ... import apply_rotary_pos_emb` 局部导入，
        # 所以改模块属性对这一层生效（每次调用都会重新查一次模块）。
        qw.apply_rotary_pos_emb = lambda q, k, cos, sin, *a, **kw: (q, k)  # noqa: ARG005
    elif mode == "no_norm":
        qw.Qwen2RMSNorm.forward = lambda self, x: x  # noqa: ARG005  # pyright: ignore[reportAttributeAccessIssue]
    elif mode == "no_silu":
        orig = qw.Qwen2MLP.__init__

        def init(self, config):  # noqa: ANN001
            orig(self, config)
            self.act_fn = torch.nn.Identity()

        qw.Qwen2MLP.__init__ = init
    elif mode != "full":
        raise SystemExit(f"未知模式：{mode}")


def run_mode(model: str, mode: str, rows: int, bs: int, ctx: int) -> dict:
    from engine import PagedEngine

    patch_mode(mode)
    per_row = -(-ctx // bs)
    eng = PagedEngine(model, num_blocks=per_row * rows + 64,
                      block_size=bs, max_rows=rows)
    eng.enable_compile_decode()
    eng.capture((rows,))

    blocks = [[i * per_row + j for j in range(per_row)] for i in range(rows)]
    positions = [ctx - 1] * rows
    toks = [500] * rows

    def step():
        eng._stage_many(blocks, positions, toks, rows, rows)
        eng._graphs[rows].replay()
        torch.cuda.synchronize()

    ms = bench(step)
    print(f"  {mode:8s} {ms:7.3f} ms/步  {rows / ms * 1000:7.0f} tok/s")
    del eng
    torch.cuda.empty_cache()
    return {"mode": mode, "ms": ms}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=384)
    ap.add_argument("--modes", default="full,no_rope,no_norm,no_silu")
    args = ap.parse_args()

    rows: dict[str, float] = {}
    print("  消融（每个模式重建引擎并重新捕获）：")
    for mode in args.modes.split(","):
        r = run_mode(args.model, mode.strip(), args.rows, args.block_size, args.ctx)
        rows[r["mode"]] = r["ms"]
    base = rows.get("full")
    if base:
        print("\n  相对 full 的差值：")
        for k, v in rows.items():
            if k != "full":
                print(f"    {k:8s} 省 {base - v:7.3f} ms"
                      f"（{(base - v) / base * 100:5.1f}%）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
