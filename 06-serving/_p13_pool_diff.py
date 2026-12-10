"""池里到底哪几个格子变了：两遍之间 diff 第 0 层的 K/V 池。

前一步 `_p12_attn_inputs.py` 发现：第 0 层进 kernel 的 q 两遍逐位相同，但 K/V 池
的摘要不同（k sum 99562.70 vs 99566.67、v sum 11.753 vs 12.783），且摘要本身
是稳定的（同一张量连算两次相同）。说明两遍之间确实有格子被改写。

这里把第 0 层的池整份留下，第二遍结束后逐元素 diff，打印差异单元格的下标，
并换算成 (block, slot, head, dim)，看写的是不是同一批位置、值从哪来。
"""

from __future__ import annotations

import argparse

import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--layer", type=int, default=0)
    args = ap.parse_args()

    import engine as eng_mod
    from engine import PagedEngine

    eng = PagedEngine(args.model, num_blocks=1024, block_size=16, max_rows=args.rows)
    ids = (eng.tokenizer("请用一句话介绍你自己。")["input_ids"] * 4)[:64]
    need = (len(ids) + 16 + 16) // 16 + 1
    blocks = [list(range(r * 8, r * 8 + need)) for r in range(8)]
    for r in range(8):
        eng.prefill(r, ids, 0, blocks[r])
    for i in range(args.rows):
        if i < 8:
            eng._stage_row(i, blocks[i], len(ids), tok=ids[(i * 7) % len(ids)])
        else:
            eng._stage_row(i, [eng.scratch_block], 1, tok=0)
    eng._qlen = 1
    eng._pos0 = 0
    eng._active_rows = args.rows

    orig = eng_mod.paged_decode
    state = {"pass": 0, "saved": None, "layer": 0}
    writes: list[tuple] = []

    def wrapped(q, pk, pv, bt, seq, bs, scale, *a, **kw):
        li = state["layer"]
        state["layer"] += 1
        if li != args.layer:
            return orig(q, pk, pv, bt, seq, bs, scale, *a, **kw)

        if state["pass"] == 0:
            state["saved"] = (pk.detach().clone(), pv.detach().clone())
            print(f"  第0层 pass0: k sum={pk.float().sum().item():.6f} "
                  f"v sum={pv.float().sum().item():.6f}")
        else:
            k0, v0 = state["saved"]
            dk = (pk != k0)
            dv = (pv != v0)
            print(f"  第0层 pass1: k sum={pk.float().sum().item():.6f} "
                  f"v sum={pv.float().sum().item():.6f}")
            print(f"  变化的格子：K {int(dk.sum())} 个 / V {int(dv.sum())} 个")
            for name, d in (("K", dk), ("V", dv)):
                idx = d.nonzero()
                if idx.numel() == 0:
                    continue
                print(f"  {name} 前 6 个：")
                for row in idx[:6].tolist():
                    b, t, h, dd = row
                    print(f"    block={b} slot={t} head={h} dim={dd}")
                blks = sorted(set(idx[:, 0].tolist()))
                slots = sorted(set(idx[:, 1].tolist()))
                print(f"    涉及块 {blks}，槽位 {slots}")
        return orig(q, pk, pv, bt, seq, bs, scale, *a, **kw)

    eng_mod.paged_decode = wrapped
    try:
        with torch.no_grad():
            for p in range(2):
                state["pass"] = p
                state["layer"] = 0
                eng.model(input_ids=eng.ids[:args.rows],
                          position_ids=eng.pos[:args.rows],
                          use_cache=False, return_dict=True)
    finally:
        eng_mod.paged_decode = orig
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
