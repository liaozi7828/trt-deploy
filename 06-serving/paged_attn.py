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

int8 版本（`_paged_decode_q8`）：KV 以 int8 存、**每头每通道一个** fp32 scale 反量化
（`SKP`/`SVP` 是指针，形状 `HKV×D`）。在 kernel 里多做一次乘加，换来 KV 显存减半。
prefill 路径统一走 fp16 池（写入时量化），避免 int8 的 prefill kernel 也要维护一份。

为什么 scale 细到通道级而不是每层一个标量：K 里有极少数离群通道（本项目实测 L8 的
`|K|max = 223`，同层典型值只有 ~10）。一个标量覆盖整层，量化步长被撑到 1.75，正常值只剩
5 个量化格 —— 实测 attention 输出误差 17%、整句生成退化成「。。。。」；per-channel 后降到 1%。
V 也一样（per-layer 往返 1.7% vs per-channel 0.40%）。

⚠️ 这些 kernel 的结构与 p5/m3b、p5/m4b 里已经跑通并逐位对拍过的版本一致
（`max|diff| ≈ 7.6e-06`，相对 2.6e-04）。本文件相对 p5 的增量只有 int8 分支，
它需要在有 GPU 的机器上跑 `python _selftest_kernel.py` 才算验过。
"""

# pyright: reportInvalidTypeForm=false
#
# 为什么只关这一条：Triton kernel 用 `HQ: tl.constexpr` 这种注解声明"编译期常量"，
# 而 Pylance 认为 `tl.constexpr` 不是类型，于是对每个这样的参数报
# 「类型表达式中不允许使用变量」。这些注解**在运行期不会被当类型求值**：
# 本文件有 `from __future__ import annotations`，注解是字符串，由 Triton 的 jit
# 自己解析成 constexpr；GPU 侧 `_selftest_kernel.py` 已逐位验过 kernel 能跑。
# 关掉这一条，文件其余部分（未定义名、参数个数、返回值用法）仍会被检查。
#
# 启动语法 `kernel[grid](..., num_warps=8)` 的 `num_warps` 会被判"没有这个参数"，
# 因为 pyright 用的是 `JITFunction.__getitem__` 的签名，而真正的参数由 Triton
# 在编译期展开。这类误报在调用点上用 `# pyright: ignore[reportCallIssue]` 单点关，
# 不整体关 —— 整文件关掉会把"少传了一个张量"这类真错一起吞掉。

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:                                     # 只给类型检查器看的"理想世界"
    import triton
    import triton.language as tl

    # 只给类型：`: bool = bool()` 让检查器知道它是 bool，且不会走到 else 分支。
    # 写成纯注解 `HAVE_TRITON: bool` 会被判"未绑定"（下面 `if HAVE_TRITON:` 要用值）。
    HAVE_TRITON: bool = bool()
else:                                                 # 运行期：Triton 是可选依赖
    try:
        import triton
        import triton.language as tl

        HAVE_TRITON = True
    except Exception:                                 # noqa: BLE001
        triton = None                                 # type: ignore[assignment]
        tl = None                                     # type: ignore[assignment]
        HAVE_TRITON = False

# 注意：kernel 里**不能**引用模块级常量。
#   Triton 3.x 的 @jit 只允许访问「实例化成 constexpr」的全局变量，普通的
#   `NEG_INF = -1e30` 会在编译期报：
#     NameError("Cannot access global variable NEG_INF from within @jit'ed function")
#   所以每个 kernel 内部直接写 -1e30 字面量（共 6 处，改的时候要一起改）。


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

        m_i = tl.full([1], -1e30, tl.float32)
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
            s = tl.where(kp < seq, s, -1e30)
            m_new = tl.maximum(m_i, tl.max(s, 0))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new)
            l_i = l_i * alpha + tl.sum(p, 0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        out = acc / l_i
        tl.store(Out + b * s_ob + h * s_oh + offs_d, out.to(tl.float16))

    @triton.jit
    def _paged_decode_gqa(
        Q, K, V, BT, SEQ, Out,
        s_qb, s_qh,                      # Q 的 stride（(rows,hq,d) 连续）
        s_k_blk, s_k_t, s_k_h,           # K 的 stride
        s_v_blk, s_v_t, s_v_h,
        s_bt_b, s_bt_t,
        s_ob, s_oh,
        HKV: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
        D: tl.constexpr, BS: tl.constexpr, SM_SCALE: tl.constexpr,
    ):
        """GQA 共享版 decode：一个 program 算**同一 KV 头的 G 个 query 头**。

        为什么要这一版（`_p33_compose.py` 的实测）：一步 25.7 ms 里注意力占
        **32.3%**（8.30 ms）。旧 kernel 的 grid 是 `rows × hq`，于是同一行里
        7 个 query 头各自把同一份 KV 再读一遍 —— 名义字节 50 MB/层，实际要
        读 7 倍。改成 grid `rows × hkv` 后 K/V 每块只读一次、在寄存器里复用
        给 G 个 q 头。

        `GP` 是 G 向上取到 2 的幂（tl.arange 的要求），q 的越界头用 mask 读 0，
        这些列算出来的结果直接丢掉（store 也带 mask）——它们不会污染其他列，
        因为 softmax 是逐列独立的。

        tl.dot 的形状约束是 M/N/K ≥ 16，所以 GP 至少 16（G=7 时浪费 9 列）。
        """
        pid = tl.program_id(0)
        b = pid // HKV
        kvh = pid % HKV
        seq = tl.load(SEQ + b)
        offs_g = tl.arange(0, GP)
        offs_d = tl.arange(0, D)
        gmask = offs_g < G
        # 第 kvh 个 KV 头对应第 kvh*G .. kvh*G+G-1 个 query 头
        # （HF 的 GQA 是"连续分组"，与旧 kernel 里 `h * HKV // HQ` 等价）
        h = kvh * G + offs_g
        q = tl.load(Q + b * s_qb + h[:, None] * s_qh + offs_d[None, :],
                    mask=gmask[:, None], other=0.0)              # (GP, D)

        m_i = tl.full([GP], -1e30, tl.float32)
        l_i = tl.zeros([GP], tl.float32)
        acc = tl.zeros([GP, D], tl.float32)

        nblk = tl.cdiv(seq, BS)
        for i in range(0, nblk):
            blk = tl.load(BT + b * s_bt_b + i * s_bt_t)
            offs_t = tl.arange(0, BS)
            kp = i * BS + offs_t
            k = tl.load(K + blk * s_k_blk + offs_t[:, None] * s_k_t
                        + kvh * s_k_h + offs_d[None, :])         # (BS, D)
            s = tl.dot(q, tl.trans(k)) * SM_SCALE                # (GP, BS)
            s = tl.where(kp[None, :] < seq, s, -1e30)
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(V + blk * s_v_blk + offs_t[:, None] * s_v_t
                        + kvh * s_v_h + offs_d[None, :])         # (BS, D)
            # p 转 fp16 只影响最后几位（与 flash attention 同一种折中），
            # 判据是对拍：`_selftest_kernel` 里和旧 kernel 的 max|diff|
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
            m_i = m_new

        out = acc / l_i[:, None]
        tl.store(Out + b * s_ob + h[:, None] * s_oh + offs_d[None, :],
                 out.to(tl.float16), mask=gmask[:, None])

    @triton.jit
    def _paged_decode_q8(
        Q, Kq, Vq, SKP, SVP, BT, SEQ, Out,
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

        # K 和 V 的反量化 scale 都是**每头每通道一个**（`SKP`/`SVP` 是指针，
        # 形状 HKV×D）。为什么必须细到通道级而不是每层一个标量：
        # K 里存在极少数"离群通道"（本项目实测 L8 的 |K|max = 223，而同一层
        # 典型值只有 ~10）。用一个标量覆盖整层，量化步长会被那个离群值撑到
        # 1.75，正常值只剩 5 个量化格 —— 实测 attention 输出误差 17%，整句
        # 生成退化成「。。。。」；改成 per-channel 后降到 1% 量级。
        # V 同理（实测 per-layer 往返 1.7% vs per-channel 0.40%）。
        sk_vec = tl.load(SKP + kvh * D + offs_d)      # (D,)
        sv_vec = tl.load(SVP + kvh * D + offs_d)      # (D,)

        m_i = tl.full([1], -1e30, tl.float32)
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
            k = kq.to(tl.float32) * sk_vec[None, :]
            v = vq.to(tl.float32) * sv_vec[None, :]
            s = tl.sum(k * q[None, :].to(tl.float32), axis=1) * SM_SCALE
            s = tl.where(kp < seq, s, -1e30)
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
    def _paged_decode_q8_gqa(
        Q, Kq, Vq, SKP, SVP, BT, SEQ, Out,
        s_qb, s_qh,
        s_k_blk, s_k_t, s_k_h,
        s_v_blk, s_v_t, s_v_h,
        s_bt_b, s_bt_t,
        s_ob, s_oh,
        HKV: tl.constexpr, G: tl.constexpr, GP: tl.constexpr,
        D: tl.constexpr, BS: tl.constexpr, SM_SCALE: tl.constexpr,
    ):
        """GQA 共享版 **int8** decode：一个 program 算同一 KV 头的 G 个 query 头。

        为什么要有这一版（`_p39_kv_bytes.py` 的实测）：
          - 旧的 `_paged_decode_q8` grid 是 `rows × hq`，同一行里 7 个 query 头
            各自把同一份 KV 再读一遍（7 倍冗余读），实测有效带宽只有
            55–87 GB/s，比 fp16 还慢到 0.35–0.69×；
          - fp16 的 GQA 版（`_paged_decode_gqa`）grid 是 `rows × hkv`，已经贴住
            D2D 拷贝上限（ctx128 313.9 GB/s、ctx512 264.3 GB/s）。
        所以 int8 想赢只能走 GQA 共享：每块 K/V 只读一次、在寄存器里分给 G 个
        头，再把字节数减半。

        反量化必须发生在 `tl.dot` **之前**：`k_scale/sv_scale` 是每头每通道一个，
        `sum_d q_d * k_d * s_d` 里的 `s_d` 无法提到 dot 之外（对 K 而言它按通道
        加权，不是整体缩放），所以这里先 `int8 → fp32 → ×scale → fp16`，再用
        fp16 `tl.dot`。代价是每个元素两次转换，收益是 K/V 的全局读写减半。

        `GP` 是 G 向上取到 2 的幂（`tl.arange` 的要求、且 `tl.dot` 的 M ≥ 16），
        越界头用 mask 读 0，那些列算完直接丢掉（`store` 也带 mask）—— softmax
        逐列独立，不会污染真实头。
        """
        pid = tl.program_id(0)
        b = pid // HKV
        kvh = pid % HKV
        seq = tl.load(SEQ + b)
        offs_g = tl.arange(0, GP)
        offs_d = tl.arange(0, D)
        gmask = offs_g < G
        h = kvh * G + offs_g
        q = tl.load(Q + b * s_qb + h[:, None] * s_qh + offs_d[None, :],
                    mask=gmask[:, None], other=0.0)              # (GP, D)

        # scale 形状 (HKV, D) 连续 → 第 kvh 个 KV 头从 kvh*D 开始
        sk_vec = tl.load(SKP + kvh * D + offs_d)                 # (D,)
        sv_vec = tl.load(SVP + kvh * D + offs_d)                 # (D,)

        m_i = tl.full([GP], -1e30, tl.float32)
        l_i = tl.zeros([GP], tl.float32)
        acc = tl.zeros([GP, D], tl.float32)

        nblk = tl.cdiv(seq, BS)
        for i in range(0, nblk):
            blk = tl.load(BT + b * s_bt_b + i * s_bt_t)
            offs_t = tl.arange(0, BS)
            kp = i * BS + offs_t
            kq = tl.load(Kq + blk * s_k_blk + offs_t[:, None] * s_k_t
                         + kvh * s_k_h + offs_d[None, :])        # (BS, D) int8
            vq = tl.load(Vq + blk * s_v_blk + offs_t[:, None] * s_v_t
                         + kvh * s_v_h + offs_d[None, :])
            k = (kq.to(tl.float32) * sk_vec[None, :]).to(tl.float16)
            v = (vq.to(tl.float32) * sv_vec[None, :]).to(tl.float16)
            s = tl.dot(q, tl.trans(k)) * SM_SCALE                # (GP, BS)
            s = tl.where(kp[None, :] < seq, s, -1e30)
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
            m_i = m_new

        out = acc / l_i[:, None]
        tl.store(Out + b * s_ob + h[:, None] * s_oh + offs_d[None, :],
                 out.to(tl.float16), mask=gmask[:, None])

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

        m_i = tl.full([BM], -1e30, tl.float32)
        l_i = tl.zeros([BM], tl.float32)
        acc = tl.zeros([BM, D], tl.float32)

        # 只需要扫到「本 m-block 最后一个 query 能看到的位置」，不必扫完整个 chunk：
        #   本块最后一个 query 的绝对位置 = pos0 + start + BM - 1，
        #   再与 length-1 取小。少扫的部分原来会被 mask 掉，纯属多算。
        nblk = tl.cdiv(tl.minimum(pos0 + start + BM, length), BS)
        for i in range(0, nblk):
            blk = tl.load(BT + b * s_bt_b + i * s_bt_t)
            offs_t = tl.arange(0, BS)
            kp = i * BS + offs_t
            k = tl.load(K + blk * s_k_blk + offs_t[:, None] * s_k_t
                        + kvh * s_k_h + offs_d[None, :] * s_k_d)
            v = tl.load(V + blk * s_v_blk + offs_t[:, None] * s_v_t
                        + kvh * s_v_h + offs_d[None, :] * s_v_d)
            s = tl.dot(q, tl.trans(k)) * SM_SCALE          # (BM, BS)
            s = tl.where(kp[None, :] <= limit[:, None], s, -1e30)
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

    @triton.jit
    def _paged_prefill_q8(
        Q, Kq, Vq, SKP, SVP, BT, POS, LEN, Out,
        s_qb, s_qh, s_qt, s_qd,
        s_k_blk, s_k_t, s_k_h, s_k_d,
        s_v_blk, s_v_t, s_v_h, s_v_d,
        s_bt_b, s_bt_t,
        s_ob, s_oh, s_ot, s_od,
        HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
        BS: tl.constexpr, BM: tl.constexpr, T: tl.constexpr,
        SM_SCALE: tl.constexpr,
    ):
        """int8 池的 prefill：与 `_paged_prefill` 同构，只在读池时反量化。

        为什么需要它：int8 池原本的 prefill 走 `gather_sdpa`（纯 torch：按块表
        拼 dense KV + 显式 causal mask + SDPA）。块数少时无所谓，但 32k 上下文
        时每个 chunk 都要拼 `(1, 32768, 2, 64)` 再算一次带 mask 的 dense
        attention —— 实测 32 个 chunk 跑不完 300 s 超时，而 fp16 用 Triton
        kernel 只要 4.6 s。这条路径必须也有 kernel，int8 才能用在长上下文。

        反量化在 `tl.dot` 之前（per-channel scale 无法提到 dot 之外，理由同
        `_paged_decode_q8_gqa`），M = BM = 16、N/K = 16/64 满足 tl.dot 约束。
        """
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

        pos0 = tl.load(POS + b)
        length = tl.load(LEN + b)
        limit = tl.minimum(pos0 + offs_m, length - 1)

        sk_vec = tl.load(SKP + kvh * D + offs_d)                 # (D,)
        sv_vec = tl.load(SVP + kvh * D + offs_d)

        m_i = tl.full([BM], -1e30, tl.float32)
        l_i = tl.zeros([BM], tl.float32)
        acc = tl.zeros([BM, D], tl.float32)

        nblk = tl.cdiv(tl.minimum(pos0 + start + BM, length), BS)
        for i in range(0, nblk):
            blk = tl.load(BT + b * s_bt_b + i * s_bt_t)
            offs_t = tl.arange(0, BS)
            kp = i * BS + offs_t
            kq = tl.load(Kq + blk * s_k_blk + offs_t[:, None] * s_k_t
                         + kvh * s_k_h + offs_d[None, :] * s_k_d)
            vq = tl.load(Vq + blk * s_v_blk + offs_t[:, None] * s_v_t
                         + kvh * s_v_h + offs_d[None, :] * s_v_d)
            k = (kq.to(tl.float32) * sk_vec[None, :]).to(tl.float16)
            v = (vq.to(tl.float32) * sv_vec[None, :]).to(tl.float16)
            s = tl.dot(q, tl.trans(k)) * SM_SCALE          # (BM, BS)
            s = tl.where(kp[None, :] <= limit[:, None], s, -1e30)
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
def _check_row_tensor(name: str, t, rows: int) -> None:
    """校验「按行取值的张量」参数。

    为什么单独校验：kernel 里对它们做的是 `tl.load(POS + b)`，
    要求它是**指针**。传 Python int（或 0 维张量）时 Triton 会把它当标量，
    报一句很难懂的
        Unsupported ptr type triton.language.int32 in `tl.load`
    —— 报错点在内核编译期，离真正的调用点隔了二十层。这里提前拦住并说清楚。
    """
    if not isinstance(t, torch.Tensor):
        raise TypeError(
            f"{name} 必须是 1 维 int32 张量（kernel 里按行 tl.load 取值），"
            f"收到 {type(t).__name__}。改成 "
            f"torch.tensor([{name}], dtype=torch.int32, device=...) 即可。")
    if t.dim() != 1:
        raise ValueError(f"{name} 必须是 1 维，收到 shape={tuple(t.shape)}")
    if t.numel() < rows:
        raise ValueError(f"{name} 的元素数 {t.numel()} 少于行数 {rows}")


def _gqa_ok(hq: int, hkv: int, d: int, block_size: int) -> bool:
    """能不能走 GQA 共享版 kernel（形状约束 + 开关）。

    约束来自 `tl.dot`：M/N/K 都要 ≥ 16，所以 `d`、`block_size` 得够大，
    `GP` 固定 16；`G` 取 2..16（G=1 是 MHA，共享没意义还白占 16 行）。
    开关 `PAGED_DECODE_GQA=0` 强制走旧 kernel（A/B 用，见 `_p35_gqa_ab.py`）。
    """
    if os.environ.get("PAGED_DECODE_GQA", "1") == "0":
        return False
    if hkv <= 0 or hq % hkv:
        return False
    g = hq // hkv
    return 2 <= g <= 16 and d >= 16 and block_size >= 16


def paged_decode(q: torch.Tensor, pool_k: torch.Tensor, pool_v: torch.Tensor,
                 block_table: torch.Tensor, seq: torch.Tensor,
                 block_size: int, scale: float,
                 k_scale: torch.Tensor | None = None,
                 v_scale: torch.Tensor | None = None,
                 _force_gqa: bool | None = None) -> torch.Tensor:
    """一次 decode 的 attention。

    q           : (rows, n_q_heads, 1, head_dim) —— 与 HF 的布局一致
                  （也接受 (rows, n_q_heads, head_dim)，返回同秩；engine 走这条）
    block_table : (rows, max_blocks) int32，只读
    seq         : (rows,) int32，每行当前长度（含正在算的这个 token）
    k_scale     : int8 池必填，`(n_kv_heads, head_dim)` 张量，**每头每通道**
    v_scale     : int8 池必填，同上（V 也是每头每通道 —— 实测 V 的离群通道
                  也会把 per-layer 标量撑爆：1.73% → 0.40%）
    返回         : 与 q 同秩，fp16

    `k_scale/v_scale` 不为 None 时走 int8 路径（pool 是 int8）。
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
    _check_row_tensor("seq", seq, rows)
    if pool_k.dtype == torch.int8:
        if k_scale is None or v_scale is None:
            raise ValueError("int8 池必须同时给 k_scale / v_scale")
        out = _decode_q8(q, pool_k, pool_v, k_scale, v_scale,
                         block_table, seq, block_size, scale,
                         _force_gqa=_force_gqa)
        return out.squeeze(2) if squeezed else out
    hkv = pool_k.shape[2]
    # GQA 共享版：grid 从 rows×hq 降到 rows×hkv，同一份 K/V 只读一次。
    # A/B 用 `_force_gqa=False` 强制走旧 kernel（见 `_p35_gqa_ab.py`），
    # 环境变量 `PAGED_DECODE_GQA=0` 是给整条服务用的全局开关。
    use_gqa = _gqa_ok(hq, hkv, d, block_size) if _force_gqa is None else _force_gqa
    if use_gqa:
        g = hq // hkv
        out = torch.empty_like(q)
        _paged_decode_gqa[(rows * hkv,)](
            q, pool_k, pool_v, block_table, seq, out,
            q.stride(0), q.stride(1),
            pool_k.stride(0), pool_k.stride(1), pool_k.stride(2),
            pool_v.stride(0), pool_v.stride(1), pool_v.stride(2),
            block_table.stride(0), block_table.stride(1),
            out.stride(0), out.stride(1),
            HKV=hkv, G=g, GP=16, D=d, BS=block_size, SM_SCALE=scale,
            num_warps=4,                  # pyright: ignore[reportCallIssue]
        )
        return out.squeeze(2) if squeezed else out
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
        num_warps=1,                      # pyright: ignore[reportCallIssue]  (见文件头说明)
    )
    return out.squeeze(2) if squeezed else out


def _decode_q8(q, pool_k, pool_v, k_scale, v_scale, block_table, seq,
               block_size: int, scale: float,
               _force_gqa: bool | None = None) -> torch.Tensor:
    rows, hq, _, d = q.shape
    hkv = pool_k.shape[2]
    # K/V 的 scale 是**每头每通道一个** → 必须是指针（张量），不能是标量：
    # 一个标量覆盖整层会被离群通道撑爆（实测 L8 步长 1.75，attention 输出
    # 误差 17%，整句生成退化成「。。。。」）。标量进来直接报错，不静默降级。
    kp = _scale_ptr(k_scale, "k_scale", hkv, d, q.device)
    vp = _scale_ptr(v_scale, "v_scale", hkv, d, q.device)
    out = torch.empty(rows, hq, 1, d, dtype=torch.float16, device=q.device)
    # int8 也走 GQA 共享：旧 q8 kernel 每行把同一份 KV 读 hq/hkv = 7 遍，
    # 实测有效带宽只有 55–87 GB/s（比 fp16 还慢）；共享版每块只读一次。
    use_gqa = _gqa_ok(hq, hkv, d, block_size) if _force_gqa is None else _force_gqa
    if use_gqa:
        g = hq // hkv
        _paged_decode_q8_gqa[(rows * hkv,)](
            q, pool_k, pool_v, kp, vp, block_table, seq, out,
            q.stride(0), q.stride(1),
            pool_k.stride(0), pool_k.stride(1), pool_k.stride(2),
            pool_v.stride(0), pool_v.stride(1), pool_v.stride(2),
            block_table.stride(0), block_table.stride(1),
            out.stride(0), out.stride(1),
            HKV=hkv, G=g, GP=16, D=d, BS=block_size, SM_SCALE=scale,
            num_warps=4,                  # pyright: ignore[reportCallIssue]
        )
        return out
    _paged_decode_q8[(rows * hq,)](
        q, pool_k, pool_v, kp, vp, block_table, seq, out,
        q.stride(0), q.stride(1),
        pool_k.stride(0), pool_k.stride(1), pool_k.stride(2),
        pool_v.stride(0), pool_v.stride(1), pool_v.stride(2),
        block_table.stride(0), block_table.stride(1),
        out.stride(0), out.stride(1),
        HQ=hq, HKV=hkv, D=d, BS=block_size, SM_SCALE=scale,
        num_warps=1,                      # pyright: ignore[reportCallIssue]  (见文件头说明)
    )
    return out


def _scale_ptr(scale, name: str, hkv: int, d: int, device) -> torch.Tensor:
    """把 per-channel scale 规整成 kernel 能用的连续 fp32 指针。"""
    if not torch.is_tensor(scale):
        raise TypeError(
            f"int8 KV 的 {name} 必须是张量 (n_kv_heads, head_dim)；"
            f"收到 {type(scale).__name__}。K/V 都存在离群通道，"
            "per-layer 标量会把量化步长撑到正常值的几十倍。")
    t = scale.reshape(-1).contiguous().to(device=device, dtype=torch.float32)
    if t.numel() != hkv * d:
        raise ValueError(f"{name} 元素数 {t.numel()} != n_kv_heads*head_dim = {hkv * d}")
    return t


def paged_prefill(q: torch.Tensor, pool_k: torch.Tensor, pool_v: torch.Tensor,
                  block_table: torch.Tensor, pos: torch.Tensor,
                  length: torch.Tensor, block_size: int, scale: float,
                  bm: int = 16, k_scale=None, v_scale=None) -> torch.Tensor:
    """一个 chunk 的 prefill attention（causal，行内长度各不相同）。

    q      : (rows, n_q_heads, T, head_dim)
    pos    : (rows,) int32 —— 这个 chunk 第一个 token 的绝对位置
    length : (rows,) int32 —— 该行**总共**有多少 token（含本 chunk）
    k_scale/v_scale : int8 池必填，`(n_kv_heads, head_dim)`，每头每通道
    """
    require_triton()
    rows, hq, t, d = q.shape
    hkv = pool_k.shape[2]
    _check_row_tensor("pos", pos, rows)
    _check_row_tensor("length", length, rows)
    out = torch.empty_like(q)
    n_mb = triton.cdiv(t, bm)
    grid = (rows * hq * n_mb,)
    if pool_k.dtype == torch.int8:
        if k_scale is None or v_scale is None:
            raise ValueError("int8 池必须同时给 k_scale / v_scale")
        kp = _scale_ptr(k_scale, "k_scale", hkv, d, q.device)
        vp = _scale_ptr(v_scale, "v_scale", hkv, d, q.device)
        _paged_prefill_q8[grid](
            q, pool_k, pool_v, kp, vp, block_table, pos, length, out,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            pool_k.stride(0), pool_k.stride(1), pool_k.stride(2), pool_k.stride(3),
            pool_v.stride(0), pool_v.stride(1), pool_v.stride(2), pool_v.stride(3),
            block_table.stride(0), block_table.stride(1),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            HQ=hq, HKV=hkv, D=d, BS=block_size, BM=bm, T=t, SM_SCALE=scale,
            num_warps=1,                  # pyright: ignore[reportCallIssue]
        )
        return out
    _paged_prefill[grid](
        q, pool_k, pool_v, block_table, pos, length, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        pool_k.stride(0), pool_k.stride(1), pool_k.stride(2), pool_k.stride(3),
        pool_v.stride(0), pool_v.stride(1), pool_v.stride(2), pool_v.stride(3),
        block_table.stride(0), block_table.stride(1),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        HQ=hq, HKV=hkv, D=d, BS=block_size, BM=bm, T=t, SM_SCALE=scale,
        num_warps=1,                      # pyright: ignore[reportCallIssue]  (见文件头说明)
    )
    return out


# ============================================================ 写入工具
def block_of(block_table: torch.Tensor, row: int, pos: int,
             block_size: int) -> tuple[int, int]:
    """token 位置 → (物理块号, 块内偏移)。纯 Python 版，供调度器侧核对用。"""
    return int(block_table[row, pos // block_size]), pos % block_size


def chan_scale_tensor(scale, hkv: int, d: int, device,
                      dtype=torch.float32, name: str = "scale") -> torch.Tensor:
    """把 per-channel 的量化 scale 规整成能广播到 `(n, hkv, d)` 的 `(1, hkv, d)`。

    K 和 V 共用（两个都是每头每通道一个）。
    形状接受 `(hkv, d)` 或 `(hkv*d,)`。**标量直接报错**：per-layer 标量会被
    离群通道撑爆（实测 K 的 L8 步长 1.75、attention 输出误差 17%，生成退化成
    「。。。。」），所以不做静默降级，也不留开关。
    """
    if not torch.is_tensor(scale):
        raise TypeError(
            f"{name} 必须是张量 (n_kv_heads, head_dim)；收到 {type(scale).__name__}。"
            "per-layer 标量会被离群通道撑大量化步长")
    t = scale.to(device=device, dtype=dtype)
    if t.numel() != hkv * d:
        raise ValueError(
            f"{name} 元素数 {t.numel()} != n_kv_heads*head_dim = {hkv}*{d}")
    return t.reshape(1, hkv, d)


def write_tokens(pool_k: torch.Tensor, pool_v: torch.Tensor,
                 block_table: torch.Tensor, row: int, start: int,
                 keys: torch.Tensor, values: torch.Tensor,
                 block_size: int, k_scale=None,
                 v_scale=None) -> None:
    """把一段 (n, hkv, d) 的 KV 写进池子的指定行。

    用一次高级索引完成（每次写入是**一个 kernel**，不是 n 个）：
        blk = block_table[row, (start+i) // bs]
        off = (start+i) % bs
        pool_k[blk, off] = keys[i]

    池是 int8 时必须给 `k_scale/v_scale`（对称量化，`round(x/s)` 截到 ±127）。
    两者都是 `(hkv, d)` 张量（每头每通道）。直接 `.to(torch.int8)` 会截断成
    0/±1，那是**静默的全错**，所以这里硬拦。
    """
    n = keys.shape[0]
    if n == 0:
        return
    int8 = pool_k.dtype == torch.int8
    if int8:
        if k_scale is None or v_scale is None:
            raise ValueError("池是 int8，写入必须给 k_scale / v_scale")
        hkv, d = pool_k.shape[2], pool_k.shape[3]
        ks = chan_scale_tensor(k_scale, hkv, d, keys.device, name="k_scale")
        vs = chan_scale_tensor(v_scale, hkv, d, values.device, name="v_scale")
        k_src = torch.clamp((keys.float() / ks).round(), -127, 127).to(torch.int8)
        v_src = torch.clamp((values.float() / vs).round(), -127,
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


def channel_scale(x: torch.Tensor, floor: float = 1e-6) -> torch.Tensor:
    """per-(head, channel) 的对称量化 scale = max|x| / 127，形状 `(hkv, d)`。

    `x` 的形状是 `(..., hkv, d)`（例如一块池 `(n_blocks, bs, hkv, d)` 或
    `(n_tokens, hkv, d)`），除最后两维之外全部 reduce。
    """
    if x.numel() == 0:
        raise ValueError("channel_scale 收到空张量")
    m = x.detach().float().abs().flatten(0, -3).amax(dim=0)   # (hkv, d)
    return m.clamp_min(floor * 127.0) / 127.0


def quantize_kv(keys: torch.Tensor, values: torch.Tensor,
                k_scale, v_scale
                ) -> tuple[torch.Tensor, torch.Tensor, float]:
    """fp16 → int8（对称量化），K 和 V 都是**每头每通道**一个 scale。

    为什么粒度必须细到通道级：`scale = absmax/127`，只要某一维有离群值，
    该维的量化步长就被撑大，正常值只剩几个量化格。本项目实测 L8 的
    |K|max = 223 而同一层典型值 ~10 —— per-layer 标量时步长 1.75、
    attention 输出误差 17%、整句生成退化成「。。。。」；改成 per-channel
    后降到 1% 量级。V 也一样（per-layer 往返 1.7% vs per-channel 0.40%）。
    所以两者都用 `(hkv, d)` 张量，不再有"K 细 V 粗"的不对称结构。

    返回 `(kq, vq, 截断率)`。截断率 = 被 clamp 掉的元素比例 —— 用固定 scale
    标定时它应当是 0；不为 0 就说明 scale 估小了，量化误差会失控。

    为什么不做 per-block scale：一块里会被多次追加写入（decode 每步一个字），
    块级 scale 需要每次写入都更新并让已写入的值跟着变 —— 那就不是量化而是
    重写了。
    """
    hkv, d = keys.shape[-2], keys.shape[-1]
    ks = chan_scale_tensor(k_scale, hkv, d, keys.device, name="k_scale")
    vs = chan_scale_tensor(v_scale, hkv, d, values.device, name="v_scale")
    kf = keys.float() / ks
    vf = values.float() / vs
    # 截断率按 |x/s| > 127.5 统计，而不是 > 127：`absmax/127` 这个 scale 会让
    # 最大的那个元素恰好等于 127，float32 除法再 rounding 一下就可能变成
    # 127.0000x —— 它 `.round()` 之后仍然精确回到 127，**没有丢信息**。
    # 真正丢信息的是越过 127.5（round 到 128 再被 clamp 回 127）的值。
    k_clip = (kf.abs() > 127.5).sum().item()
    v_clip = (vf.abs() > 127.5).sum().item()
    n = max(1, kf.numel() + vf.numel())
    kq = torch.clamp(kf.round(), -127, 127).to(torch.int8)
    vq = torch.clamp(vf.round(), -127, 127).to(torch.int8)
    return kq, vq, (k_clip + v_clip) / n


def gather_sdpa(q: torch.Tensor, pool_k: torch.Tensor, pool_v: torch.Tensor,
                block_table: torch.Tensor, seq: torch.Tensor,
                block_size: int, scale: float, k_scale=None,
                v_scale=None) -> torch.Tensor:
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
    if block_table.dim() != 2:
        raise ValueError(f"block_table 必须是 2 维 (rows, blocks)，收到 "
                         f"{tuple(block_table.shape)}")
    if block_table.shape[0] < rows:
        raise ValueError(f"block_table 只有 {block_table.shape[0]} 行，"
                         f"但 q 有 {rows} 行（块的赋值错了）")
    maxlen = int(seq.max().item())
    nblk = max(1, (maxlen + block_size - 1) // block_size)
    if nblk > block_table.shape[1]:
        raise ValueError(f"seq 最长 {maxlen} 需要 {nblk} 块，但块表只有 "
                         f"{block_table.shape[1]} 列")
    # ⚠️ 必须按 `rows` 切行。引擎传进来的是**整张** (max_rows, max_blocks) 表，
    #   只按列切（`block_table[:, :nblk]`）会把别的行也拖进来 —— 于是 idx 的元素
    #   数是 `max_rows * nblk * bs` 而 reshape 目标是 `rows * nblk * bs`，
    #   报错长得像"块数不对"其实行数不对：
    #       RuntimeError: shape '[1, 16]' is invalid for input of size 64
    #   （max_rows=4、nblk=1、bs=16 → 64）。fp16 走 Triton paged_prefill，只有
    #   int8 池的 prefill 会调这个函数，所以它藏了很久。
    blks = block_table[:rows, :nblk].long()                 # (rows, nblk)
    nb, bs = pool_k.shape[0], pool_k.shape[1]
    idx = (blks[:, :, None] * bs + torch.arange(bs, device=q.device)[None, None, :])
    idx = idx.reshape(rows, nblk * bs)                      # (rows, nblk*bs)
    k = pool_k.reshape(nb * bs, hkv, d)[idx]                # (rows, L, hkv, d)
    v = pool_v.reshape(nb * bs, hkv, d)[idx]
    if pool_k.dtype == torch.int8:
        if k_scale is None or v_scale is None:
            raise ValueError("int8 池必须同时给 k_scale / v_scale")
        ks = chan_scale_tensor(k_scale, hkv, d, q.device, name="k_scale")
        vs = chan_scale_tensor(v_scale, hkv, d, q.device, name="v_scale")
        k = (k.float() * ks).to(torch.float16)
        v = (v.float() * vs).to(torch.float16)
    k = k[:, :maxlen].transpose(1, 2)                       # (rows, hkv, L, d)
    v = v[:, :maxlen].transpose(1, 2)
    # ⚠️ 这里必须同时上**两个 mask**：padding（超过 seq 的槽位）和 **causal**
    #   （不能看未来）。只上 padding mask 的话 q_len == 1 完全正确（最后那个
    #    token 前面没有任何未来位置），但 q_len > 1 的 prefill 会**看到未来**
    #   —— int8 池的 prefill 正好走这条路，实测让 logits 相对误差到 85%、
    #   生成退化成「。。。。」。这个 bug 之所以活了很久，是因为所有 decode
    #   形状的自检都只跑 q_len == 1。
    short = seq < qlen
    if bool(short.any()):
        raise ValueError(
            f"prefill chunk 长度 {qlen} 超过该行总长 {seq[short].tolist()}："
            "调用方的 pos/seq 记账错了")
    kpos = torch.arange(maxlen, device=q.device).view(1, 1, maxlen)
    qpos = (torch.arange(qlen, device=q.device).view(1, qlen)
            + (seq.view(rows, 1) - qlen))                   # (rows, qlen)
    keep = (kpos <= qpos.view(rows, qlen, 1)) \
        & (kpos < seq.view(rows, 1, 1))
    keep = keep.view(rows, 1, qlen, maxlen)
    out = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=keep, scale=scale, enable_gqa=(hq != hkv))
    return out.squeeze(2) if squeezed else out
