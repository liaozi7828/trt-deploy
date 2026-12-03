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

import calib_text
from paged_attn import (HAVE_TRITON, channel_scale, gather_sdpa, paged_decode,
                        paged_prefill, quantize_kv, require_triton,
                        write_tokens)

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'OK ' if cond else 'FAIL'} {name}" + (f" · {detail}" if detail else ""))
    if not cond:
        FAILS.append(name)


def warn(msg: str) -> None:
    """提示但不计入失败：用来标注"这条检查虽然通过，但分辨力不足"。"""
    print(f"  WARN {msg}")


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

    # ------------------------------------------------------------------ 4b
    print("\n=== 4b. prefill（q_len > 1）的 causal 正确性 ===")
    # 为什么单独一节：`gather_sdpa` 曾经只上 padding mask、忘了 causal，
    #   q_len == 1 时**完全看不出问题**（最后那个 token 前面没有未来），
    #   但 int8 池的 prefill 正是走 gather_sdpa → logits 相对误差 85%、
    #   生成退化成「。。。。」。下面的不变量不需要任何参照实现：
    #   v[t] 的全部元素都等于 t，那么位置 t 的输出是 {0..t} 的凸组合，
    #   必然落在 [0, t] 内。偷看未来会立刻 > t。
    bt1 = torch.arange(2, dtype=torch.int32, device=device).reshape(1, 2)
    tq = bs
    p1k, p1v = make_pools(2, bs, hkv, d, device=device)
    grad = torch.arange(tq, device=device, dtype=torch.float16).view(tq, 1)
    for h in range(hkv):
        p1v[0][:, h, :] = grad.expand(tq, d)
        p1k[0][:, h, :] = torch.randn(bs, d, device=device, dtype=torch.float16)
    q1 = torch.randn(1, hq, tq, d, device=device, dtype=torch.float16)
    pos1 = torch.tensor([0], dtype=torch.int32, device=device)
    len1 = torch.tensor([tq], dtype=torch.int32, device=device)
    o_gs = gather_sdpa(q1, p1k, p1v, bt1, len1, bs, scale)
    got = o_gs[0, :, :, 0].float()                       # (hq, tq)
    want_max = torch.arange(tq, device=device).float().view(1, tq)
    causal_ok = bool((got <= want_max + 2e-2).all()) and bool((got >= -2e-2).all())
    check("gather_sdpa 不偷看未来（输出 ∈ [0, t]）", causal_ok,
          f"越界 {(got > want_max + 2e-2).sum().item()} 项 · "
          f"最大 {got.max().item():.2f} vs 上界 {tq - 1}")

    o_pf = paged_prefill(q1, p1k, p1v, bt1, pos1, len1, bs, scale)
    rel_pf = float((o_pf.float() - o_gs.float()).norm() / o_gs.float().norm())
    check("paged_prefill（kernel） vs gather_sdpa（torch）", rel_pf < 2e-2,
          f"rel={rel_pf:.3e}")

    # ------------------------------------------------------------------ 5
    print("\n=== 5. int8 KV ===")
    k_f = pk.float()
    v_f = pv.float()
    # K 和 V 都用**每头每通道**的 scale（与引擎一致）。
    # 只给标量的话 `paged_decode` 会直接抛 TypeError —— 那是故意的：
    # 两个都存在离群通道，标量 scale 会让 attention 输出误差涨到 17%。
    k_scale = channel_scale(pk)                    # (hkv, d) fp32
    v_scale = channel_scale(pv)                    # (hkv, d) fp32
    kq, vq, clip = quantize_kv(pk, pv, k_scale, v_scale)
    k_deq = kq.float() * k_scale.view(1, 1, hkv, d)
    v_deq = vq.float() * v_scale.view(1, 1, hkv, d)
    rel_q = float((k_deq - k_f).norm() / k_f.norm())
    rel_vq = float((v_deq - v_f).norm() / v_f.norm())
    check("int8 量化误差（相对 < 1e-2）", rel_q < 1e-2,
          f"k rel={rel_q:.3e} · v rel={rel_vq:.3e} · 截断率={clip * 100:.4f}%")
    check("截断率为 0", clip == 0.0, f"{clip:.6f}")
    # 标量 scale 必须被拦下（防止有人退回粗粒度）
    # 这里**故意**传 float 而不是张量：签名要求 Tensor，本用例就是在验类型校验
    # 真的生效（`_scale_ptr` 会抛 TypeError）。所以对这两处故意违规关掉检查。
    try:
        paged_decode(q, kq, vq, bt, seqs, bs, scale, 0.5, 0.5)  # pyright: ignore[reportArgumentType]
        scalar_rejected = False
    except TypeError:
        scalar_rejected = True
    check("标量 scale 被 TypeError 拦下", scalar_rejected)
    pk8, pv8 = kq, vq
    out_k8 = paged_decode(q, pk8, pv8, bt, seqs, bs, scale, k_scale, v_scale)
    rel8 = float((out_k8.float() - out_g.float()).norm() / out_g.float().norm())
    check("int8 kernel 相对 fp16（< 3e-2）", rel8 < 3e-2, f"rel={rel8:.3e}")

    # ------------------------------------------------------------------ 6
    print("\n=== 6. CUDA Graph（decode 一步） ===")
    # 捕获窗口里有一个硬规矩：**不能有任何主机同步**。
    #   写错法 1：int(pos[0]) / .item()  → 捕获期直接报错
    #   写错法 2：torch.tensor([...]) 新建张量 → 在捕获里建张量会走另一条分配路径
    # 所以下面全部用「预先分配好的张量 + 原地写 + 设备端下标」：
    #   p // bs、p % bs 由 GPU 算出来，index_put_ 是 kernel，可捕获。
    gpk, gpv = make_pools(nb, bs, hkv, d, device=device)
    gbt = torch.arange(nb, dtype=torch.int32, device=device).reshape(1, nb)
    # ⚠️ 起点必须从 bs 开始，而且 bs 之前的那段是「只读上下文」。
    #   一开始我让 gpos 从 0 开始、gseq=bs，等于每步 attention 都会读到
    #   0..bs-1 里**还没写过**的位置；那些位置的内容在两次运行之间是不同的
    #   （第一次运行写过、第二次没复位），于是 eager 与 replay 比的是
    #   "两段不同的输入"，不是"捕获是否忠实"。这就是上一版 FAIL 的真因：
    #       eager [61,61,29,29,61,60] vs graph [35,35,43,43,5,5]
    #   现在：0..bs-1 是固定上下文（永不被写），写入从 bs 开始往后追加。
    gseq = torch.full((1,), bs, dtype=torch.int32, device=device)   # 当前 KV 长度
    gpos = torch.full((1,), bs, dtype=torch.long, device=device)    # 下一个写入位置
    kseq = torch.randn(nb * bs, hkv, d, device=device, dtype=torch.float16)
    vseq = torch.randn(nb * bs, hkv, d, device=device, dtype=torch.float16)
    gq = torch.empty(1, hq, 1, d, device=device, dtype=torch.float16)
    gids = torch.zeros(1, 1, dtype=torch.long, device=device)
    gbt_flat = torch.arange(nb, dtype=torch.long, device=device)   # gbt 只有一行
    # 这张表只用来制造「上一步的 token 影响下一步的输入」——
    # 没有 lm_head 的裸 attention 没有词表，但必须有反馈链，
    # 否则每步输入恒等、token 恒等，"图与 eager 一致"就等于什么都没证明。
    gemb = torch.randn(64, hq, d, device=device, dtype=torch.float16)

    # ⚠️ 捕获窗口里的另一条硬规矩：**不要用 0 维张量当下标**。
    #   `t[scalar_tensor]` 会走 select 语义 → PyTorch 需要把那个值取回主机 →
    #   capture 立即被作废（cudaErrorStreamCaptureInvalidated）。
    #   一律改成 index_select / index_put_（纯 kernel，下标全程留在显存里）。
    def step():
        idx = gpos                                       # (1,) int64
        blk = gbt_flat.index_select(0, idx // bs)        # (1,) int64
        off = idx % bs                                   # (1,) int64
        gpk.index_put_((blk, off), kseq.index_select(0, idx))
        gpv.index_put_((blk, off), vseq.index_select(0, idx))
        o = paged_decode(gq, gpk, gpv, gbt, gseq, bs, scale)
        # 只为造一个确定性的"token"：取第 0 个头的输出做 argmax。
        tok = o[:, 0, 0, :].argmax(dim=-1, keepdim=True).long()      # (1, 1)
        gq.copy_(gemb.index_select(0, gids.view(-1)).reshape(1, hq, 1, d))
        gids.copy_(tok)
        gpos.add_(1)
        gseq.add_(1)

    def reset_state():
        gpos.fill_(bs)
        gseq.fill_(bs)
        gids.zero_()
        gq.copy_(gemb[0].reshape(1, hq, 1, d))
        # 把 bs 之后的追加区清零：两次运行的起点要**逐位相同**，
        # 否则上一次运行写下的 KV 会漏进这一次的输入。
        gpk.view(-1, hkv, d)[bs:].zero_()
        gpv.view(-1, hkv, d)[bs:].zero_()

    for _ in range(3):                       # 热身：Triton JIT 必须在捕获前完成
        step()
    torch.cuda.synchronize()
    before = int(gpos[0])
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()                               # 捕获期 kernel 不执行，状态不会前进
    torch.cuda.synchronize()
    check("捕获期间 kernel 未执行（gpos 前后相同）",
          int(gpos[0]) == before, f"gpos {before} → {int(gpos[0])}")

    reset_state()
    snap0 = gpk.view(-1, hkv, d)[bs:].clone()   # 追加区的起点
    ctx0 = gpk[0].clone()                       # 块 0 = 只读上下文（位置 0..bs-1）
    eager = []
    for _ in range(args.steps):
        step()
        eager.append(int(gids[0, 0]))        # 捕获之外，允许同步
    reset_state()
    # 这条是上一版 FAIL 之后加的：先证明"两次运行的起点真的相同"，
    # 再去比结果。否则 FAIL 到底是"图不忠实"还是"起点不同"，分不清。
    check("重置后追加区逐位归零（两次起点相同）",
          torch.equal(snap0, gpk.view(-1, hkv, d)[bs:]))
    graph = []
    for _ in range(args.steps):
        g.replay()
        graph.append(int(gids[0, 0]))
    check("只读上下文区（块 0）全程未被写",
          torch.equal(ctx0, gpk[0]))
    # token 全相同会让这条检查失去分辨力，所以同时报"有多少个不同的 token"
    n_uniq = len(set(eager))
    check("图与 eager 逐位一致", eager == graph,
          f"{eager} vs {graph} · 不同 token 数={n_uniq}")
    if n_uniq <= 1:
        warn("token 只有一种取值，这条一致性检查的分辨力很弱（换个 seed 或调大 --steps 再看）")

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

        print("\n=== 8. 真模型 token 对比（vs HF 原路径，可选） ===")
        # 上面那条只证明"没崩"。真正要证明的是：分页池 + 分页 kernel
        # 算出来的 token 与 HF 原路径**逐位一致**。
        # 参考实现故意不用 KV cache —— 每步把整段序列重算一遍，
        # 最笨但最可信（不依赖 cache API 的版本差异）。
        L, steps = len(prompt), 5
        ref, cur = [], list(prompt)
        # ⚠️ 参考路径必须先撤掉分页 patch，否则它自己也会走分页 kernel，
        #   这条检查就退化成"分页 vs 分页"。unpatch 之后 `eng.model` 用的是
        #   HF 原生 attention（DynamicCache 不走分页池）。
        eng.unpatch()
        try:
            with torch.no_grad():
                for _ in range(steps):
                    o = eng.model(input_ids=torch.tensor([cur], device=eng.device),
                                  use_cache=False)
                    nxt = int(o.logits[0, -1, :].argmax())
                    ref.append(nxt)
                    cur.append(nxt)
        finally:
            eng.patch()       # 参考跑炸了也要把 patch 装回来

        # 被测路径：一次 prefill + 逐步 decode（decode 走 max_rows 行，
        # 其余行填草稿块 —— 这一步同时验证"填充行不污染真行"）。
        nblocks = (L + steps + eng.block_size - 1) // eng.block_size + 1
        blocks = list(range(nblocks))
        got = [eng.prefill(0, prompt, 0, blocks)]
        for i in range(1, steps):
            got.append(eng.decode([0], [got[-1]], [L + i - 1], [blocks])[0])
        check("真模型 token 与 HF 逐位一致", got == ref, f"{got} vs {ref}")

        print("\n=== 9. int8 池 + CUDA Graph（引擎级，这条是补来的） ===")
        # 为什么单列一节：int8 标定会先跑一次 prefill，把 `_active_rows` 留成 1；
        # 紧接着 capture() 用 max_rows 行的 ids 捕获，patch 里却按 1 行去读 seq →
        #     ValueError: seq 的元素数 1 少于行数 16
        # fp16 永远不会碰到（没标定），所以 1–6 节全绿也照样漏掉。这就是"组合场景
        # 必须单独测"的典型：两条路径各自验过，交叉处没人验。
        eng8 = PagedEngine(args.model, num_blocks=256, block_size=16, max_rows=4,
                           kv_dtype="int8")
        calib = eng8.tokenizer(calib_text.CALIB_LONG)["input_ids"]
        eng8.calibrate(calib)
        p8 = eng8.tokenizer("你好，请介绍一下你自己。")["input_ids"]
        nb8 = (len(p8) + 8 + eng8.block_size - 1) // eng8.block_size + 1
        eager8 = [eng8.prefill(0, p8, 0, list(range(nb8)))]
        for i in range(1, 4):
            eager8.append(eng8.decode([0], [eager8[-1]], [len(p8) + i - 1],
                                      [list(range(nb8))])[0])
        # 这一节只捕获 max_rows 一张图：比较对象是"4 行 eager"，若图按 1 行跑，
        # 比的就成了"1 行 batch 对 4 行 batch"，GEMM 形状不同，逐位一致不再是
        # 必然（那不是 bug，是批处理的数值差异）。多尺寸由图 10 节单独验。
        eng8.capture(sizes=(eng8.max_rows,))   # ← 标定之后立刻捕获，就是当初崩掉的顺序
        check("int8 池在标定之后能捕获 CUDA Graph", eng8.graph_active)
        # 换一段干净块重跑：块的物理内容不能残留上一次的 KV
        blocks2 = list(range(64, 64 + nb8))
        g8 = [eng8.prefill(0, p8, 0, blocks2)]
        for i in range(1, 4):
            g8.append(eng8.decode([0], [g8[-1]], [len(p8) + i - 1], [blocks2])[0])
        check("int8 池：图与 eager 逐位一致", g8 == eager8, f"{g8} vs {eager8}")

    # ---------------------------------------------------------------- 10
    # 为什么单独一节：图的行数是**形状**，捕获时定死。只用一张 max_rows 图，
    # 1 行也要算满 16 行（实测单行 10.28 ms 对 5.20 ms，2.0 倍）。
    # vLLM 启动日志里的 `Capturing CUDA graphs (decode, FULL): 5/5` 就是同一件事。
    # 前置条件：这一节要真模型权重，所以只在给了 --model 时跑；`PagedEngine`
    # 也必须在这里重新 import —— 上面第 7 节那个 import 在 `if args.model:`
    # 分支里，函数作用域中它属于局部名，不 import 就报
    #   UnboundLocalError: cannot access local variable 'PagedEngine'
    # （容器里第一次跑就撞到了这个；裸机绿是因为裸机总是带 --model）。
    if args.model and torch.cuda.is_available():
        print("\n=== 10. 多尺寸图：路由规则与逐位一致 ===")
        from engine import PagedEngine
        eng9 = PagedEngine(args.model, num_blocks=256, block_size=16, max_rows=8)
        # 每行先有真实 KV：4 行、各跑一段 prefill
        p9 = eng9.tokenizer("多尺寸图的验证需要真实的分页 KV 才有意义。")["input_ids"]
        nb9 = (len(p9) + eng9.block_size - 1) // eng9.block_size + 1
        rows_blocks = [list(range(8 * i, 8 * i + nb9)) for i in range(4)]
        for i in range(4):
            eng9.prefill(i, p9, 0, rows_blocks[i])
        check("默认尺寸是 1/2/4/max_rows", eng9.default_graph_sizes(8) == (1, 2, 4, 8),
              str(eng9.default_graph_sizes(8)))
        eng9.capture()
        check("捕获了 4 张图", eng9.graph_sizes == (1, 2, 4, 8), str(eng9.graph_sizes))
        route = [(n, eng9._graph_for(n)) for n in (1, 2, 3, 4, 5, 8)]
        check("路由 = 最小能装下的尺寸",
              route == [(1, 1), (2, 2), (3, 4), (4, 4), (5, 8), (8, 8)], str(route))
        # 逐位一致：同样的 3 行、同样的输入，图路径 vs eager 路径（都是 3 行 batch）
        toks9 = [1234, 5678, 9012]
        pos9 = [len(p9), len(p9), len(p9)]
        bl9 = [rows_blocks[i] for i in range(3)]
        t_graph = eng9.decode([0, 1, 2], toks9, pos9, bl9)
        # eager：把最终会用的 4 行（3 真 + 1 填充）按图路径的规矩摆好再算
        for i in range(4):
            if i < 3:
                eng9._stage_row(i, bl9[i], pos9[i] + 1, tok=toks9[i])
            else:
                eng9._stage_row(i, [eng9.scratch_block], 1, tok=0)
        eng9._decode_once(rows=4)
        t_eager = eng9.tokbuf[:3, 0].tolist()
        got = [t_graph[i] for i in range(3)]
        check("3 行：图（路由到 4 行）与 eager 逐位一致", got == t_eager,
              f"{got} vs {t_eager}")

    print("\n" + "=" * 60)
    if FAILS:
        print(f"失败 {len(FAILS)} 项：{FAILS}")
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":                        # pragma: no cover
    raise SystemExit(main())
