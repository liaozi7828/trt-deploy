"""_selftest_kernel.py —— 需要 GPU + triton 的那部分验证（在 WSL 里跑）。

    ~/.venvs/torch/bin/python _selftest_kernel.py --model ~/models/Qwen2.5-0.5B-Instruct

六个主题、十项检查，从"最该先信的"到"最容易静默错的"：

  1. 块表可置换：同样的逻辑序列、不同的物理块，输出必须**逐位相同**
     —— 分页最容易犯的错是"块号算对了但顺序错了"，这条直接抓它
  2. 行独立：一行变长不该影响别的行
     —— 共享水位（dense）才会互相影响；分页不该有
  3. kernel vs gather：解码输出的 logits 相对误差 < 1e-2（fp16 量级）；
     另外验 3 维 q 的便利写法（engine 走这条）
  4. 写入位置：`write_tokens` 写完之后，从池子里读回来的值 == 写进去的值
  5. int8 KV：量化-反量化误差与截断率；截断率 > 0.01% 判失败
  6. CUDA Graph：capture 后 replay 的 token 与 eager 逐位一致

任何一条失败都会打印"期望 / 实得"，并用非 0 退出码结束。
"""

from __future__ import annotations

import argparse
import math
import sys

import torch

from paged_attn import (HAVE_TRITON, gather_sdpa, paged_decode, paged_prefill,
                        quantize_kv, require_triton, write_tokens)

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'OK ' if cond else 'FAIL'} {name}" + (f" · {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def make_pools(rows_blocks: int, bs: int, hkv: int, d: int, dtype=torch.float16,
               device="cuda"):
    nb = rows_blocks
    k = torch.randn(nb, bs, hkv, d, device=device, dtype=torch.float32)
    v = torch.randn(nb, bs, hkv, d, device=device, dtype=torch.float32)
    if dtype == torch.int8:
        return k, v
    return k.to(dtype), v.to(dtype)


def naive_attend(q, k_np, v_np, scale):
    """(hq, d) × (L, hkv, d) 的朴素注意力，用来当"最笨但最可信"的参照。"""
    hq, d = q.shape
    L, hkv, _ = k_np.shape
    g = hq // hkv
    out = torch.zeros(hq, d, device=q.device, dtype=torch.float32)
    for h in range(hq):
        kh = k_np[:, h // g, :].float()
        vh = v_np[:, h // g, :].float()
        s = (kh @ q[h].float()) * scale
        p = torch.softmax(s, dim=0)
        out[h] = p @ vh
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="", help="给了就额外跑一次真实模型对拍")
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--blocks", type=int, default=8)
    ap.add_argument("--steps", type=int, default=6)
    args = ap.parse_args(argv)

    require_triton()
    if not torch.cuda.is_available():
        print("没有 CUDA 设备，这个测试必须在 GPU 上跑", file=sys.stderr)
        return 2
    device = "cuda"
    torch.manual_seed(0)
    hq, hkv, d = 14, 2, 64
    bs, nb = args.bs, args.blocks
    scale = d ** -0.5

    # ---------------------------------------------------------------- 1 + 4
    print("\n=== 1. 块表可置换 + 4. 写入位置 ===")
    pk, pv = make_pools(nb, bs, hkv, d, device=device)
    tokens = torch.randn(nb * bs, hkv, d, device=device, dtype=torch.float16)
    vals = torch.randn(nb * bs, hkv, d, device=device, dtype=torch.float16)
    flat_k = tokens.reshape(nb * bs, hkv, d)
    flat_v = vals.reshape(nb * bs, hkv, d)

    # 同一段逻辑序列写两遍，但物理块顺序相反：
    #   第一次 bt = [0,1,..,7]（逻辑块 i → 物理块 i）
    #   第二次 bt = [7,6,..,0]（逻辑块 i → 物理块 7-i）
    # 两次"按 block_table 读回来"的内容必须都等于原始序列。
    # 如果写代码时把"逻辑块号"和"物理块号"弄混（分页最经典的错），
    # 第二次读回来会是倒序或者错位，这条立刻炸。
    read_backs = []
    for order in (list(range(nb)), list(reversed(range(nb)))):
        bt = torch.tensor([order], dtype=torch.int32, device=device)
        for i in range(nb):
            write_tokens(pk, pv, bt, 0, i * bs,
                         flat_k[i * bs:(i + 1) * bs], flat_v[i * bs:(i + 1) * bs], bs)
        row = bt[0].long()
        read_backs.append(pk[row].reshape(nb * bs, hkv, d))
        read_backs.append(pv[row].reshape(nb * bs, hkv, d))
    ok_k = torch.equal(read_backs[0], flat_k) and torch.equal(read_backs[2], flat_k)
    ok_v = torch.equal(read_backs[1], flat_v) and torch.equal(read_backs[3], flat_v)
    check("写入位置（两种块序读回都等于原序列）", ok_k and ok_v,
          f"max|diff|={float((read_backs[2] - flat_k).abs().max()):.3e}")

    # ---------------------------------------------------------------- 2 + 3
    print("\n=== 2. 行独立 + 3. kernel vs gather ===")
    # 契约是 4 维 (rows, hq, 1, d)。3 维只是便利写法，单独在第 3 条后半段验。
    q = torch.randn(args.rows, hq, 1, d, device=device, dtype=torch.float16)
    bt = torch.zeros(args.rows, nb, dtype=torch.int32, device=device)
    for r in range(args.rows):
        base = (r * 2) % max(1, nb - 2)
        bt[r] = torch.arange(base, base + nb, device=device) % nb
    seqs = torch.tensor([min(nb * bs, (r + 2) * bs) for r in range(args.rows)],
                        dtype=torch.int32, device=device)
    out_k = paged_decode(q, pk, pv, bt, seqs, bs, scale)
    out_g = gather_sdpa(q, pk, pv, bt, seqs, bs, scale)
    rel = float((out_k.float() - out_g.float()).norm() / out_g.float().norm())
    check("kernel vs gather（相对误差 < 1e-2）", rel < 1e-2, f"rel={rel:.3e}")

    out_k3 = paged_decode(q[:, :, 0, :], pk, pv, bt, seqs, bs, scale)
    check("3 维 q 的便利写法（返回同秩、数值一致）",
          tuple(out_k3.shape) == (args.rows, hq, d)
          and torch.equal(out_k3, out_k[:, :, 0, :]),
          f"shape={tuple(out_k3.shape)}")

    seqs2 = seqs.clone()
    seqs2[1] = min(nb * bs, seqs2[1] + bs)         # 只改第 1 行长度
    out_k2 = paged_decode(q, pk, pv, bt, seqs2, bs, scale)
    same0 = torch.equal(out_k[0], out_k2[0]) and torch.equal(out_k[2], out_k2[2])
    check("行独立（改第 1 行长度，第 0/2 行不变）", same0)

    # 与"最笨的"朴素实现比一次，防止 kernel 和 gather 一起错
    r0 = 0
    L = int(seqs[r0])
    k_np = pk[bt[r0, :math.ceil(L / bs)].long()].reshape(-1, hkv, d)[:L]
    v_np = pv[bt[r0, :math.ceil(L / bs)].long()].reshape(-1, hkv, d)[:L]
    ref = naive_attend(q[r0, :, 0, :], k_np, v_np, scale)
    rel_naive = float((out_k[r0, :, 0, :].float() - ref).norm() / ref.norm())
    check("kernel vs 朴素循环（相对误差 < 2e-2）", rel_naive < 2e-2,
          f"rel={rel_naive:.3e}")

    # ------------------------------------------------------------------ 5
    print("\n=== 5. int8 KV ===")
    k_f = pk.float()
    v_f = pv.float()
    k_scale = float(k_f.abs().max()) / 127.0 + 1e-8
    v_scale = float(v_f.abs().max()) / 127.0 + 1e-8
    kq, vq, clip = quantize_kv(pk, pv, k_scale, v_scale)
    k_deq = kq.float() * k_scale
    rel_q = float((k_deq - k_f).norm() / k_f.norm())
    check("int8 量化误差（相对 < 1e-2）", rel_q < 1e-2,
          f"rel={rel_q:.3e} · 截断率={clip * 100:.4f}%")
    check("截断率为 0", clip == 0.0, f"{clip:.6f}")
    pk8, pv8 = kq, vq
    out_k8 = paged_decode(q, pk8, pv8, bt, seqs, bs, scale, k_scale, v_scale)
    rel8 = float((out_k8.float() - out_g.float()).norm() / out_g.float().norm())
    check("int8 kernel 相对 fp16（< 3e-2）", rel8 < 3e-2, f"rel={rel8:.3e}")

    # ------------------------------------------------------------------ 6
    print("\n=== 6. CUDA Graph（decode 一步） ===")
    ids = torch.zeros(1, 1, dtype=torch.long, device=device)
    pos = torch.zeros(1, 1, dtype=torch.long, device=device)

    def step():
        write_tokens(pk, pv, bt, 0, int(pos[0, 0]), tokens[:1], vals[:1], bs)
        o = paged_decode(q[:1], pk, pv, bt, torch.tensor([bs], dtype=torch.int32,
                                                         device=device), bs, scale)
        ids.copy_(o[:, 0, 0, :1].argmax(dim=-1, keepdim=True).long())
        pos.add_(1)

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    pos.zero_()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    torch.cuda.synchronize()
    pos.zero_()
    eager = []
    for _ in range(args.steps):
        step()
        eager.append(int(ids[0, 0]))
    pos.zero_()
    graph = []
    for _ in range(args.steps):
        g.replay()
        graph.append(int(ids[0, 0]))
    check("图与 eager 逐位一致", eager == graph, f"{eager} vs {graph}")

    # ------------------------------------------------------- 可选：真模型
    if args.model:
        print("\n=== 7. 真模型端到端（可选） ===")
        from engine import PagedEngine
        eng = PagedEngine(args.model, num_blocks=256, block_size=16, max_rows=4)
        prompt = eng.tokenizer("你好，请介绍一下你自己。")["input_ids"]
        a = eng.prefill(0, prompt, 0, [0, 1, 2])
        b = eng.decode([0], [a], [len(prompt)], [[0, 1, 2]])
        check("prefill/decode 能跑通", isinstance(a, int) and 0 in b,
              f"prefill→{a}, decode→{b}")

    print("\n" + "=" * 60)
    if FAILS:
        print(f"失败 {len(FAILS)} 项：{FAILS}")
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":                        # pragma: no cover
    raise SystemExit(main())
