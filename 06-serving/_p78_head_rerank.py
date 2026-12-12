"""head 的两段式能不能救精度：int8 出 top-k → 用 fp16 权重把这 k 列精确重算。

只量两件事：`topk` 本身的代价，以及"真 top-1 落在 int8 的 top-k 里"的比例。
"""

from __future__ import annotations

import argparse

import torch

from int8_linear import Int8Linear


def bench(fn, iters: int = 20, warm: int = 5) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--k", type=int, default=32)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16)
    w = m.lm_head.weight.detach().cuda()          # (vocab, hidden)
    del m
    torch.cuda.empty_cache()
    lin = torch.nn.Linear(896, w.shape[0], bias=False, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        lin.weight.copy_(w)
    x = torch.randn(args.rows, 896, device="cuda", dtype=torch.float16) * 3
    ref = x.float() @ w.float().t()
    got = Int8Linear(lin).cuda()(x).float()

    top1 = got.argmax(-1)
    truth = ref.argmax(-1)
    print(f"int8 直接 argmax 与 fp16 一致 {float((top1 == truth).float().mean()) * 100:.1f}%")

    t_all = bench(lambda: torch.topk(got, args.k, dim=-1))
    print(f"topk({args.k}) 代价 {t_all:.4f} ms")
    for k in (8, 16, 32, 64):
        idx = torch.topk(got, k, dim=-1).indices
        hit = (idx == truth[:, None]).any(-1).float().mean() * 100
        # 重算：gather 权重后 bmm
        t_r = bench(lambda: torch.bmm(x.float().unsqueeze(1),
                                      w[idx].float().transpose(1, 2)))
        print(f"  k={k:>3} 真 top-1 命中 {hit:5.1f}%  gather+bmm {t_r:.4f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
