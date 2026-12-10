"""非确定性从哪一层开始：冻结状态跑两遍，逐层比 hidden states。

`_p7_kernel_det.py` 已确认：不设开关时，同一份冻结输入连跑两遍，
真实行（0..7）的 logits 差 2-6，填充行（8..15）恒 0。填充行 nblk=1、
真实行 nblk=4 —— 差异只出现在"要循环 4 个块"的行上。

这里给每一层挂 hook，跑两遍，打印每层输出在真实行/填充行上的 max|diff|，
定位到底是注意力（我们的 Triton kernel）、还是 MLP（cuBLAS）先分叉。
"""

from __future__ import annotations

import argparse

import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=16)
    args = ap.parse_args()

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

    caps: dict[str, list[torch.Tensor]] = {}
    handles = []

    def hook(name: str):
        def f(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            if not torch.is_tensor(t):
                return
            caps.setdefault(name, []).append(t.detach().clone())
        return f

    for li, layer in enumerate(eng.model.model.layers):
        handles.append(layer.register_forward_hook(hook(f"layer{li}")))
        if li == 0:
            handles.append(layer.self_attn.register_forward_hook(hook("L0.attn")))
            handles.append(layer.mlp.register_forward_hook(hook("L0.mlp")))
            handles.append(layer.input_layernorm.register_forward_hook(hook("L0.in_norm")))
    handles.append(eng.model.model.norm.register_forward_hook(hook("norm")))
    handles.append(eng.model.lm_head.register_forward_hook(hook("lm_head")))

    with torch.no_grad():
        for _ in range(2):
            eng.model(input_ids=eng.ids[:args.rows], position_ids=eng.pos[:args.rows],
                      use_cache=False, return_dict=True)

    for h in handles:
        h.remove()

    print(f"== 逐层 max|diff|（行 0..7 真实 / 行 8..15 填充）")
    for name, outs in caps.items():
        if len(outs) < 2:
            continue
        d = (outs[1].float() - outs[0].float()).abs()
        # 形状：layer 输出 (rows, n, hidden)；lm_head 输出 (rows, n, vocab)
        real = d[:8].amax().item()
        pad = d[8:].amax().item() if d.shape[0] > 8 else 0.0
        print(f"  {name:8s} 形状={tuple(outs[0].shape)} 真实={real:.3e} 填充={pad:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
