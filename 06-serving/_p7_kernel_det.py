"""冻结状态后连跑：多行（16 行）decode 前向本身确定吗。

前面已经排掉：入参（ids/pos/seq）逐位相同、KV 池清零后差异仍在。
所以只要在"状态完全冻结"的前提下连跑同一次前向，就能判定是不是
模型/注意力 kernel 在多行形状下自己不确定。

做法：手工 prefill 八条（每条独占一段块），再按 decode 的形状 stage 好 16 行，
然后把同一份 `eng.ids / eng.pos / 块表` 连喂 4 次，逐位比 logits。
"""

from __future__ import annotations

import argparse

import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--det", action="store_true",
                    help="打开 torch.use_deterministic_algorithms(True)（配合 CUBLAS_WORKSPACE_CONFIG=:4096:8）")
    ap.add_argument("--warn", action="store_true",
                    help="只警告不报错（warn_only），把不确定的算子名字打出来")
    args = ap.parse_args()

    if args.warn:
        import warnings

        warnings.simplefilter("always")
        torch.use_deterministic_algorithms(True, warn_only=True)
        print("== 确定性算法已开启（仅警告）")
    if args.det:
        torch.use_deterministic_algorithms(True)
        print("== 确定性算法已开启")

    from engine import PagedEngine

    eng = PagedEngine(args.model, num_blocks=1024, block_size=16, max_rows=args.rows)
    ids = (eng.tokenizer("请用一句话介绍你自己。")["input_ids"] * 4)[:64]

    blocks = []
    for r in range(8):
        start = r * 8
        need = (len(ids) + 16 + 16) // 16 + 1
        blocks.append(list(range(start, start + need)))
    for r in range(8):
        eng.prefill(r, ids, 0, blocks[r])

    # 按 decode 的方式 stage 全部行：前 8 行是真请求（每行 token 各不相同），后 8 行是草稿
    for i in range(args.rows):
        if i < 8:
            eng._stage_row(i, blocks[i], len(ids), tok=ids[(i * 7) % len(ids)])
        else:
            eng._stage_row(i, [eng.scratch_block], 1, tok=0)
    eng._qlen = 1
    eng._pos0 = 0
    eng._active_rows = args.rows

    logs = []
    with torch.no_grad():
        for _ in range(4):
            out = eng.model(input_ids=eng.ids[:args.rows], position_ids=eng.pos[:args.rows],
                            use_cache=False, return_dict=True)
            logs.append(out.logits.detach().clone())

    print(f"== 冻结状态连跑 4 次（{args.rows} 行）")
    for k in range(1, 4):
        d = (logs[k].float() - logs[0].float()).abs().amax(dim=(1, 2))
        ta = logs[0].argmax(-1).flatten().tolist()
        tb = logs[k].argmax(-1).flatten().tolist()
        per_row = [round(float(v), 3) for v in d.tolist()]
        print(f"  #{k}: 逐行 max|diff|={per_row}")
        print(f"      argmax 相同的行={[i for i in range(args.rows) if ta[i] == tb[i]]}")
    print(f"  各行 argmax：{logs[0].argmax(-1).flatten().tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
