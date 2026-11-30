"""paged_attn.py —— 分页 KV 的 attention kernel（Triton）+ 写入工具。

分页 KV 的物理布局（这是全套代码里唯一必须记牢的约定）：

    pool_k[layer] : (num_blocks, block_size, n_kv_heads, head_dim)
    pool_v[layer] : 同上
    block_table   : (rows, max_blocks_per_row) int32  —— 逻辑块号 → 物理块号
    seq           : (rows,) int32                     —— 每行"当前长度"

一条 token 的物理位置 = `pool_k[l][bt[r, pos // bs], pos % bs]`。
**每行长度可以不同**，这就是分页相对"共享一个水位"的唯一硬优势。

两个 kernel：
  · `_paged_decode`  —— q_len == 1（decode 步）。grid = (rows * n_q_heads,)，
    一个 program 负责一行一个头，循环扫过该行的所有块。
  · `_paged_prefill` —— q_len >= 1（chunked prefill）。flash 风格 online softmax，
    grid = (rows * n_q_heads, cdiv(chunk_size, BM))。

为什么 decode 不写成矩阵乘：q_len=1 时 QK^T 是 1×L 的向量点积，用 `tl.sum`
比 `tl.dot` 的 (16,64)x(64,16) 少做 15/16 的无用功。

int8 版本（`_paged_decode_q8`）：KV 以 int8 存、per-tensor(per-layer) scale 反量化。
在 kernel 里多做一次乘加，换来 KV 显存减半。prefill 路径统一走 fp16 池
（写入时量化），避免 int8 的 prefill kernel 也要维护一份。

⚠️ 这些 kernel 的结构与 p5/m3b、p5/m4b 里已经跑通并逐位对拍过的版本一致
（`max|diff| ≈ 7.6e-06`，相对 2.6e-04）。本文件相对 p5 的增量只有 int8 分支，
它需要在有 GPU 的机器上跑 `python _selftest_kernel.py` 才算验过。
"""

from __future__ import annotations

import torch

try:                                                  # Triton 是可选依赖
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except Exception:                                     # noqa: BLE001
    triton = None                                     # type: ignore[assignment]
    tl = None                                         # type: ignore[assignment]
    HAVE_TRITON = False

NEG_INF = -1e30


def require_triton() -> None:
    if not HAVE_TRITON:
        raise RuntimeError(
            "没有 triton。分页 attention 的 kernel 路径需要它：\n"
            "    pip install triton\n"
            "（纯 torch 的 `gather + SDPA` 兜底路径不需要 triton，见 gather_sdpa）"
        )


# ============================================================ decode 内核
if HAVE_TRITON:

    @triton.jit
    def _paged_decode(
        Q, K, V, BT, SEQ, Out,
        s_qb, s_qh,                      # Q 的 stride（(rows,hq,d) 连续）
        s_k_blk, s_k_t, s_k_h,           # K 的 stride
        s_v_blk, s_v_t, s_v_h,
        s_bt_b, s_bt_t,
        s_ob, s_oh,
        HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
        BS: tl.constexpr, SM_SCALE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // HQ
        h = pid % HQ
        # GQA：n_q_heads 个 query 头共享 n_kv_heads 个 KV 头（14 → 2）。
        kvh = h * HKV // HQ

        seq = tl.load(SEQ + b)
        offs_d = tl.arange(0, D)
        q = tl.load(Q + b * s_qb + h * s_qh + offs_d)

        m_i = tl.full([1], NEG_INF, tl.float32)
        l_i = tl.zeros([1], tl.float32)
        acc = tl.zeros([D], tl.float32)

        nblk = tl.cdiv(seq, BS)
        for i in range(0, nblk):
            blk = tl.load(BT + b * s_bt_b + i * s_bt_t)
            offs_t = tl.arange(0, BS)
            kp = i * BS + offs_t
            k = tl.load(K + blk * s_k_blk + offs_t[:, None] * s_k_t
                        + kvh * s_k_h + offs_d[None, :])
            v = tl.load(V + blk * s_v_blk + offs_t[:, None] * s_v_t
                        + kvh * s_v_h + offs_d[None, :])
            s = tl.sum(k * q[None, :], axis=1) * SM_SCALE
            s = tl.where(kp < seq, s, NEG_INF)
            m_new = tl.maximum(m_i, tl.max(s, 0))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new)
            l_i = l_i * alpha + tl.sum(p, 0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        out = acc / l_i
        tl.store(Out + b * s_ob + h * s_oh + offs_d, out.to(tl.float16))

    @triton.jit
    def _paged_decode_q8(
        Q, Kq, Vq, SK, SV, BT, SEQ, Out,
        s_qb, s_qh,
        s_k_blk, s_k_t, s_k_h,
        s_v_blk, s_v_t, s_v_h,
        s_bt_b, s_bt_t,
        s_ob, s_oh,
        HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
        BS: tl.constexpr, SM_SCALE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b = pid // HQ
        h = pid % HQ
        kvh = h * HKV // HQ

        seq = tl.load(SEQ + b)
        offs_d = tl.arange(0, D)
        q = tl.load(Q + b * s_qb + h * s_qh + offs_d)

        # 反量化 scale：每层每张量一个标量（标定一次、全程固定）。
        # 放在循环外面读一次 —— 循环里每块再读就是 2×nblk 次多余访存。
        sk = tl.load(SK)
        sv = tl.load(SV)

        m_i = tl.full([1], NEG_INF, tl.float32)
        l_i = tl.zeros([1], tl.float32)
        acc = tl.zeros([D], tl.float32)

        nblk = tl.cdiv(seq, BS)
        for i in range(0, nblk):
            blk = tl.load(BT + b * s_bt_b + i * s_bt_t)
            offs_t = tl.arange(0, BS)
            kp = i * BS + offs_t
            kq = tl.load(Kq + blk * s_k_blk + offs_t[:, None] * s_k_t
                         + kvh * s_k_h + offs_d[None, :])
            vq = tl.load(Vq + blk * s_v_blk + offs_t[:, None] * s_v_t
                         + kvh * s_v_h + offs_d[None, :])
            k = kq.to(tl.float32) * sk
            v = vq.to(tl.float32) * sv
            s = tl.sum(k * q[None, :].to(tl.float32), axis=1) * SM_SCALE
            s = tl.where(kp < seq, s, NEG_INF)
            m_new = tl.maximum(m_i, tl.max(s, 0))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new)
            l_i = l_i * alpha + tl.sum(p, 0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        out = acc / l_i
        tl.store(Out + b * s_ob + h * s_oh + offs_d, out.to(tl.float16))

    # ======================================================== prefill 内核
    @triton.jit
    def _paged_prefill(
        Q, K, V, BT, POS, LEN, Out,
        s_qb, s_qh, s_qt, s_qd,
        s_k_blk, s_k_t, s_k_h, s_k_d,
        s_v_blk, s_v_t, s_v_h, s_v_d,
        s_bt_b, s_bt_t,
        s_ob, s_oh, s_ot, s_od,
        HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
        BS: tl.constexpr, BM: tl.constexpr, T: tl.constexpr,
        SM_SCALE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_mblocks = tl.cdiv(T, BM)
        b = pid // (HQ * n_mblocks)
        rest = pid % (HQ * n_mblocks)
        h = rest // n_mblocks
        pid_m = rest % n_mblocks
        kvh = h * HKV // HQ

        start = pid_m * BM
        offs_m = start + tl.arange(0, BM)
        offs_d = tl.arange(0, D)
        mask_m = offs_m < T

        q = tl.load(Q + b * s_qb + h * s_qh + offs_m[:, None] * s_qt
                    + offs_d[None, :] * s_qd, mask=mask_m[:, None], other=0.0)

        # `POS` 是这个 chunk 第一个 token 的**绝对**位置。块表按绝对位置索引，
        # 所以下面的 kp / limit 一律用绝对位置；`offs_m` 是 chunk 内的相对下标。
        pos0 = tl.load(POS + b)
        length = tl.load(LEN + b)
        # 这个 query 能看到的最后一个 key（含自己）
        limit = tl.minimum(pos0 + offs_m, length - 1)

        m_i = tl.full([BM], NEG_INF, tl.float32)
        l_i = tl.zeros([BM], tl.float32)
        acc = tl.zeros([BM, D], tl.float32)

        nblk = tl.cdiv(pos0 + start + T, BS)
        for i in range(0, nblk):
            blk = tl.load(BT + b * s_bt_b + i * s_bt_t)
            offs_t = tl.arange(0, BS)
            kp = i * BS + offs_t
            k = tl.load(K + blk * s_k_blk + offs_t[:, None] * s_k_t
                        + kvh * s_k_h + offs_d[None, :] * s_k_d)
            v = tl.load(V + blk * s_v_blk + offs_t[:, None] * s_v_t
                        + kvh * s_v_h + offs_d[None, :] * s_v_d)
            s = tl.dot(q, tl.trans(k)) * SM_SCALE          # (BM, BS)
            s = tl.where(kp[None, :] <= limit[:, None], s, NEG_INF)
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
            m_i = m_new

        out = acc / l_i[:, None]
        tl.store(Out + b * s_ob + h * s_oh + offs_m[:, None] * s_ot
                 + offs_d[None, :] * s_od,
                 out.to(tl.float16), mask=mask_m[:, None])


# ============================================================ 调用入口
def paged_decode(q: torch.Tensor, pool_k: torch.Tensor, pool_v: torch.Tensor,
                 block_table: torch.Tensor, seq: torch.Tensor,
                 block_size: int, scale: float,
                 k_scale: torch.Tensor | None = None,
                 v_scale: torch.Tensor | None = None) -> torch.Tensor:
    """一次 decode 的 attention。

    q           : (rows, n_q_heads, 1, head_dim) —— 与 HF 的布局一致
                  （也接受 (rows, n_q_heads, head_dim)，返回同秩；engine 走这条）
    block_table : (rows, max_blocks) int32，只读
    seq         : (rows,) int32，每行当前长度（含正在算的这个 token）
    返回         : 与 q 同秩，fp16

    `k_scale/v_scale` 不为 None 时走 int8 路径（pool 是 int8，scale 是标量）。
    """
    require_triton()
    squeezed = q.dim() == 3
    if squeezed:
        q = q.unsqueeze(2)
    elif q.dim() != 4:
        raise ValueError(f"q 必须是 3 维或 4 维，收到 {tuple(q.shape)}")
    rows, hq, qlen, d = q.shape
    if qlen != 1:
        raise ValueError(f"paged_decode 只处理 q_len == 1，收到 {qlen}")
    if pool_k.dtype == torch.int8:
        if k_scale is None or v_scale is None:
            raise ValueError("int8 池必须同时给 k_scale / v_scale")
        out = _decode_q8(q, pool_k, pool_v, k_scale, v_scale,
                         block_table, seq, block_size, scale)
        return out.squeeze(2) if squeezed else out
    hkv = pool_k.shape[2]
    out = torch.empty_like(q)
    grid = (rows * hq,)
    _paged_decode[grid](
        q, pool_k, pool_v, block_table, seq, out,
        q.stride(0), q.stride(1),
        pool_k.stride(0), pool_k.stride(1), pool_k.stride(2),
        pool_v.stride(0), pool_v.stride(1), pool_v.stride(2),
        block_table.stride(0), block_table.stride(1),
        out.stride(0), out.stride(1),
        HQ=hq, HKV=hkv, D=d, BS=block_size, SM_SCALE=scale,
        num_warps=1,
    )
    return out.squeeze(2) if squeezed else out


def _decode_q8(q, pool_k, pool_v, k_scale, v_scale, block_table, seq,
               block_size: int, scale: float) -> torch.Tensor:
    rows, hq, _, d = q.shape
    hkv = pool_k.shape[2]
    out = torch.empty(rows, hq, 1, d, dtype=torch.float16, device=q.device)
    _paged_decode_q8[(rows * hq,)](
        q, pool_k, pool_v, k_scale, v_scale, block_table, seq, out,
        q.stride(0), q.stride(1),
        pool_k.stride(0), pool_k.stride(1), pool_k.stride(2),
        pool_v.stride(0), pool_v.stride(1), pool_v.stride(2),
        block_table.stride(0), block_table.stride(1),
        out.stride(0), out.stride(1),
        HQ=hq, HKV=hkv, D=d, BS=block_size, SM_SCALE=scale,
        num_warps=1,
    )
    return out


def paged_prefill(q: torch.Tensor, pool_k: torch.Tensor, pool_v: torch.Tensor,
                  block_table: torch.Tensor, pos: torch.Tensor,
                  length: torch.Tensor, block_size: int, scale: float,
                  bm: int = 16) -> torch.Tensor:
    """一个 chunk 的 prefill attention（causal，行内长度各不相同）。

    q      : (rows, n_q_heads, T, head_dim)
    pos    : (rows,) int32 —— 这个 chunk 第一个 token 的绝对位置
    length : (rows,) int32 —— 该行**总共**有多少 token（含本 chunk）
    """
    require_triton()
    if pool_k.dtype == torch.int8:
        raise NotImplementedError(
            "prefill 路径目前只支持 fp16 池；int8 请在写 KV 时量化、"
            "prefill 用 fp16 池算（见 engine.prefill_chunk 的说明）")
    rows, hq, t, d = q.shape
    hkv = pool_k.shape[2]
    out = torch.empty_like(q)
    n_mb = triton.cdiv(t, bm)
    grid = (rows * hq * n_mb,)
    _paged_prefill[grid](
        q, pool_k, pool_v, block_table, pos, length, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        pool_k.stride(0), pool_k.stride(1), pool_k.stride(2), pool_k.stride(3),
        pool_v.stride(0), pool_v.stride(1), pool_v.stride(2), pool_v.stride(3),
        block_table.stride(0), block_table.stride(1),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        HQ=hq, HKV=hkv, D=d, BS=block_size, BM=bm, T=t, SM_SCALE=scale,
        num_warps=1,
    )
    return out


# ============================================================ 写入工具
def block_of(block_table: torch.Tensor, row: int, pos: int,
             block_size: int) -> tuple[int, int]:
    """token 位置 → (物理块号, 块内偏移)。纯 Python 版，供调度器侧核对用。"""
    return int(block_table[row, pos // block_size]), pos % block_size


def write_tokens(pool_k: torch.Tensor, pool_v: torch.Tensor,
                 block_table: torch.Tensor, row: int, start: int,
                 keys: torch.Tensor, values: torch.Tensor,
                 block_size: int, k_scale: float | None = None,
                 v_scale: float | None = None) -> None:
    """把一段 (n, hkv, d) 的 KV 写进池子的指定行。

    用一次高级索引完成（每次写入是**一个 kernel**，不是 n 个）：
        blk = block_table[row, (start+i) // bs]
        off = (start+i) % bs
        pool_k[blk, off] = keys[i]

    池是 int8 时必须给 `k_scale/v_scale`（对称量化，`round(x/s)` 截到 ±127）。
    直接 `.to(torch.int8)` 会截断成 0/±1，那是**静默的全错**，所以这里硬拦。
    """
    n = keys.shape[0]
    if n == 0:
        return
    int8 = pool_k.dtype == torch.int8
    if int8:
        if k_scale is None or v_scale is None:
            raise ValueError("池是 int8，写入必须给 k_scale / v_scale")
        k_src = torch.clamp((keys.float() / float(k_scale)).round(), -127,
                            127).to(torch.int8)
        v_src = torch.clamp((values.float() / float(v_scale)).round(), -127,
                            127).to(torch.int8)
    else:
        k_src = keys.to(pool_k.dtype)
        v_src = values.to(pool_v.dtype)
    positions = torch.arange(start, start + n, device=keys.device)
    blks = block_table[row, positions // block_size].long()   # (n,)
    offs = (positions % block_size).long()
    pool_k[blks, offs] = k_src
    pool_v[blks, offs] = v_src


def absmax_scale(x: torch.Tensor, floor: float = 1e-6) -> float:
    """对称量化用的 scale = max|x| / 127（截到 -127..127 不溢出）。"""
    m = float(x.abs().max().item()) if x.numel() else 0.0
    return max(m / 127.0, floor)


def quantize_kv(keys: torch.Tensor, values: torch.Tensor,
                k_scale: float, v_scale: float
                ) -> tuple[torch.Tensor, torch.Tensor, float]:
    """fp16 → int8（对称、per-tensor-per-layer）。

    返回 `(kq, vq, 截断率)`。截断率 = 被 clamp 掉的元素比例 —— 用固定 scale
    标定时它应当是 0；不为 0 就说明 scale 估小了，量化误差会失控。

    为什么不做 per-block scale：一块里会被多次追加写入（decode 每步一个字），
    块级 scale 需要每次写入都更新并让已写入的值跟着变 —— 那就不是量化而是
    重写了。vLLM 的 FP8 KV 也是 per-tensor/per-head 粒度。
    """
    kf = keys.float() / k_scale
    vf = values.float() / v_scale
    k_clip = (kf.abs() > 127).sum().item()
    v_clip = (vf.abs() > 127).sum().item()
    n = max(1, kf.numel() + vf.numel())
    kq = torch.clamp(kf.round(), -127, 127).to(torch.int8)
    vq = torch.clamp(vf.round(), -127, 127).to(torch.int8)
    return kq, vq, (k_clip + v_clip) / n


def gather_sdpa(q: torch.Tensor, pool_k: torch.Tensor, pool_v: torch.Tensor,
                block_table: torch.Tensor, seq: torch.Tensor,
                block_size: int, scale: float,
                k_scale: float | None = None,
                v_scale: float | None = None) -> torch.Tensor:
    """纯 torch 兜底路径：按块表拼出 dense KV 再交给 SDPA。

    三个用途：
      1. 没有 triton 时也能跑（慢，但正确）；
      2. 当 kernel 的**参照答案** —— 两条路径的 logits 必须在 1e-2 内一致；
      3. int8 池的 prefill（先 gather 再反量化，块数少所以不心疼）。

    int8 时 `k_scale/v_scale` 必填：反量化只在 gather 出来的这一小片数据上做
    （`(rows, L, hkv, d)`），不会为了反量化把整池复制成 fp16。

    q 也接受 3 维 `(rows, n_q_heads, head_dim)`（q_len == 1 的便利写法），返回同秩。
    """
    squeezed = q.dim() == 3
    if squeezed:
        q = q.unsqueeze(2)
    rows, hq, qlen, d = q.shape
    hkv = pool_k.shape[2]
    maxlen = int(seq.max().item())
    nblk = max(1, (maxlen + block_size - 1) // block_size)
    blks = block_table[:, :nblk].long()                     # (rows, nblk)
    nb, bs = pool_k.shape[0], pool_k.shape[1]
    idx = (blks[:, :, None] * bs + torch.arange(bs, device=q.device)[None, None, :])
    idx = idx.reshape(rows, nblk * bs)                      # (rows, nblk*bs)
    k = pool_k.reshape(nb * bs, hkv, d)[idx]                # (rows, L, hkv, d)
    v = pool_v.reshape(nb * bs, hkv, d)[idx]
    if pool_k.dtype == torch.int8:
        if k_scale is None or v_scale is None:
            raise ValueError("int8 池必须同时给 k_scale / v_scale")
        k = (k.float() * float(k_scale)).to(torch.float16)
        v = (v.float() * float(v_scale)).to(torch.float16)
    k = k[:, :maxlen].transpose(1, 2)                       # (rows, hkv, L, d)
    v = v[:, :maxlen].transpose(1, 2)
    keep = (torch.arange(maxlen, device=q.device)[None, :] < seq[:, None])
    keep = keep[:, None, None, :]
    out = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=keep, scale=scale, enable_gqa=(hq != hkv))
    return out.squeeze(2) if squeezed else out
