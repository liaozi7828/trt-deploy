"""engine.py —— 把 Qwen2.5 接到分页 KV 池上（torch / GPU 侧薄封装）。

⚠️ **这个文件没有在本机 GPU 上跑过**（开发沙箱访问不到 WSL 的显卡）。
   所有调度/记账逻辑都在 `scheduler.py` / `runtime.py`（20 个单测全绿），
   这里只负责"把 token 变成概率"和"把 KV 写进正确的块"。
   上 GPU 后第一件事请跑 `python _selftest_kernel.py`：它用纯 torch 的
   `gather_sdpa` 当参照答案，逐 token 对拍 Triton kernel 的输出。

四个约定（改了会**静默**出错，不是崩）：
  1. **写入位置 = 当前 KV 长度**：prefill 写 `[start, start+n)`，decode 写
     `[num_computed]`。这个数由 `scheduler.py` 算好传进来。
  2. **注意力读长度 = 写完之后的长度**（含刚写进去的 token）。
  3. **prefill 永远返回一个 token**（最后一个位置的 argmax），哪怕这次只是
     一个 chunk —— 调度器用 `num_computed` 判断该不该采信（`scheduler.py:344`）。
  4. **decode 永远按 `max_rows` 行算**（不足的行用草稿块填充）。图的 batch
     维度必须在捕获时定死，否则 replay 的 grid 对不上。
"""

from __future__ import annotations

import itertools
import os

import numpy as np
import torch

import calib_text
import kvquant
from paged_attn import paged_decode, paged_prefill, require_triton

MAX_BATCH_ROWS_DEFAULT = 64


class PagedEngine:
    """一个模型 + 一个物理 KV 池 + 一张（可选的）decode 图。

    `num_blocks` 是**真实**块数；内部会多开 1 块当草稿块（填充行走它写，
    避免污染真实请求的 KV）。
    """

    def __init__(self, model_path: str, *, num_blocks: int, block_size: int = 16,
                 max_rows: int = MAX_BATCH_ROWS_DEFAULT, kv_dtype: str = "fp16",
                 device: str | None = None,
                 torch_dtype: torch.dtype = torch.float16,
                 attn_implementation: str = "sdpa",
                 fuse_qkv: bool | None = None) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if num_blocks <= 0:
            raise ValueError(f"num_blocks 必须 > 0，收到 {num_blocks}")
        if block_size <= 0 or (block_size & (block_size - 1)) != 0:
            raise ValueError(f"block_size 应是 2 的幂，收到 {block_size}")
        if max_rows <= 0:
            raise ValueError(f"max_rows 必须 > 0，收到 {max_rows}")

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), local_files_only=True)
        # transformers 5 把 `torch_dtype=` 改名为 `dtype=`（旧名还能用但会打
        # deprecation 警告）。这里优先新名，只在 TypeError 时退旧名，
        # 4.x 与 5.x 都能跑且不刷警告。
        _kw = {"local_files_only": True, "attn_implementation": attn_implementation}
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                str(model_path), dtype=torch_dtype, **_kw)
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(
                str(model_path), torch_dtype=torch_dtype, **_kw)
        # 下面这行 pyright 会误报 "device 不能赋给参数 self"：transformers 5 的
        # `_BaseModelWithGenerate` 桩把 `.to()` 解析成了 `__call__`，于是
        # `self.device` 被当成"给模型自身传了个 device"。运行时没问题 ——
        # `_selftest_kernel.py` 第 9 节在 GPU 上跑过整条路径。
        self.model = self.model.to(self.device).eval()  # pyright: ignore[reportArgumentType]

        cfg = self.model.config
        self.cfg = cfg
        self.num_blocks = int(num_blocks)
        self.block_size = int(block_size)
        self.max_rows = int(max_rows)
        self.num_layers = int(cfg.num_hidden_layers)
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv_heads = int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads))
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // self.n_heads))
        self.scale = float(self.head_dim) ** -0.5
        # 这一行就是池的 dtype（`_make_pools` 只看它）。
        #   原来这里写死 "fp16"，于是 `PagedEngine(kv_dtype="int8")` 构造出来是
        #   "int8 的引擎 + fp16 的池"：kv_mib() 报 int8 的账（6.1 MiB 级别）、
        #   实际占的是 fp16 的两倍，直到 calibrate() 的 finally 才切过去。
        #   任何"构造完、没标定、先看一下显存"的代码都会被这个影子状态骗到
        #   （`_w50_pool_dtype.sh` 的断言就是这么炸的）。
        #   现在请求什么就是什么；没标定就前向会在 `_scales` 里明确报错，
        #   不会静默用 fp16 池跑出 int8 的名字。
        if kv_dtype not in ("fp16", "int8"):
            raise ValueError(f"kv_dtype 只支持 fp16 / int8（收到 {kv_dtype!r}）")
        self.kv_dtype = kv_dtype

        self.quant = kvquant.KvQuantConfig(kv_dtype)
        self._k_scale_t: list[torch.Tensor] = []   # 标定后每层一个 (hkv, d) 张量
        self._v_scale_t: list[torch.Tensor] = []   # 同上（V 也是 per-channel）
        self.nb = self.num_blocks + 1                 # +1 = 草稿块
        self.scratch_block = self.num_blocks
        self._float_dtype = torch_dtype               # 浮点路径用哪个 dtype（由模型决定）
        self.pool_k, self.pool_v = self._make_pools()

        max_pos = int(getattr(cfg, "max_position_embeddings", 4096))
        self.max_blocks_per_row = min(
            max(1, -(-max_pos // self.block_size)), self.num_blocks)
        self.block_table = torch.zeros((self.max_rows, self.max_blocks_per_row),
                                       dtype=torch.int32, device=self.device)
        self.seq = torch.ones((self.max_rows,), dtype=torch.int32, device=self.device)
        self.ids = torch.zeros((self.max_rows, 1), dtype=torch.long, device=self.device)
        self.pos = torch.zeros((self.max_rows, 1), dtype=torch.long, device=self.device)
        self.tokbuf = torch.zeros((self.max_rows, 1), dtype=torch.long, device=self.device)
        # 主机侧暂存（page-locked）：每步只做一次 H2D，而不是每行几次小拷贝。
        #   一次 decode 要写 max_rows 行的块表/长度/token，逐行写就是
        #   `max_rows × 5` 次小传输（48 行 = 240 次，每次几十微秒，见
        #   `_p15_step_split.py` 的 ops 口径）。这里把整张块表在 CPU 上拼好，
        #   一次 `copy_(non_blocking=True)` 拷过去。
        self._bt_cpu = torch.zeros((self.max_rows, self.max_blocks_per_row),
                                   dtype=torch.int32, pin_memory=True)
        self._sc_cpu = torch.zeros((3, self.max_rows), dtype=torch.int32,
                                   pin_memory=True)
        # 主机侧的 **numpy 视图**：`_stage_many` 每步要写 max_rows 行的块表，
        #   走 torch 索引就是每行 5 次 ATen 派发（256 行 = 1280 次，实测
        #   `_p33_compose.py` 里 staging 占一步的 14.1% = 3.63 ms）。直接写
        #   这块 pinned 内存的 numpy 视图，单次 ~0.1 µs，并且能整片广播。
        self._bt_np = self._bt_cpu.numpy()
        self._sc_np = self._sc_cpu.numpy()

        self._qlen = 1
        self._pos0 = 0
        # 批量 prefill 用：每行这个 chunk 的起始绝对位置。patch 里当指针读，
        #   **不能**用 `_pos0` 标量 —— 多行时起点各不相同（chunked prefill 的
        #   续喂位置 = 已算 token 数，各行并不一致）。
        self._pos0_rows = torch.zeros((self.max_rows,), dtype=torch.int32,
                                      device=self.device)
        self._active_rows = self.max_rows
        # 多尺寸图：`{行数: 图}`。单张图的形状在捕获时定死，所以"1 行也要按
        # max_rows 行算"是单图方案的固有浪费 —— 同卡同负载实测，单行一步
        # 16 行图 10.28 ms、1 行图 5.20 ms（2.0 倍）。vLLM 启动日志里那句
        # `Capturing CUDA graphs (decode, FULL): 5/5` 就是同一件事。
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        # 三个投影（q/k/v）合并成一次 GEMM：k、v 的 N 只有 128（0.5 个 SM 的
        #   宽度），拆成三次调用时这两次几乎白占一个 kernel 的时间（`_p25`：
        #   N=128 的 cuBLAS 只有 N=2048 的 ~18%）。合并后是一次 N=1152。
        #   默认关：先由 `_p38_qkv_ab.py` 在同一进程里 A/B，验证 token 一致再开。
        env_fuse = os.environ.get("QKV_FUSED", "0") != "0"
        self._fuse_qkv = env_fuse if fuse_qkv is None else bool(fuse_qkv)
        self._qkv_w: list[tuple[torch.Tensor, torch.Tensor, list[int]] | None] = []
        self._patch_attention()
        # decode 的入口。默认就是模型本身；`enable_compile_decode()` 会把它换成
        # inductor 编过的版本 —— **只换 decode**：prefill 的序列长度每条请求都不同，
        # 整模型交给 inductor 会按长度反复重编（每次几十秒），而 decode 只有
        # 1/2/4/…/max_rows 几种形状，且每一步都要跑。
        self.decode_model = self.model

    # ------------------------------------------------------------------ 池
    def _make_pools(self) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """按 `self.kv_dtype` 决定池的 dtype。

        池的真实 dtype **只看 `self.kv_dtype`**，不看调用者想传什么：

          - `kv_dtype == "int8"`  → int8（存量化后的值，scale 在 `self._k/_v_scale_t`）
          - 其他                  → `self._float_dtype`（模型自己的 fp16 或 bf16）

        所以标定那段是**先 `self.kv_dtype = "fp16"` 再建池**（要拿到未量化的 K/V
        去算 absmax，拿 int8 池标定等于自己标自己），标完在 `finally` 里设回
        `"int8"` 再建一次池。原来这里有个 `torch_dtype` 参数，调用处传 fp16 却
        （在 int8 模式下）拿到 int8 池，读代码时很像 bug —— 参数删掉，语义只留在
        `self.kv_dtype` 一处。
        """
        dtype = torch.int8 if self.kv_dtype == "int8" else self._float_dtype
        shp = (self.nb, self.block_size, self.n_kv_heads, self.head_dim)
        mk = lambda: torch.zeros(shp, dtype=dtype, device=self.device)  # noqa: E731
        return [mk() for _ in range(self.num_layers)], [mk() for _ in range(self.num_layers)]

    def kv_mib(self) -> float:
        return kvquant.expect_kv_mib(self.nb, self.block_size, self.num_layers,
                                     self.n_kv_heads, self.head_dim,
                                     self.quant.dtype_bytes)

    def describe(self) -> str:
        return (f"{self.num_layers} 层 · {self.n_heads} q / {self.n_kv_heads} kv 头 · "
                f"head_dim {self.head_dim} · {self.num_blocks} 块 × {self.block_size} "
                f"token（池 {self.kv_mib():.1f} MiB）· "
                + self.quant.describe(self.num_layers, self.n_kv_heads, self.head_dim))

    # ------------------------------------------------------------ attention
    def _patch_attention(self) -> None:
        """把每层 `self_attn.forward` 换成走分页池的版本。

        不用 hook 的原因：hook 拿不到"这一层该读哪些块"，而 patch 可以把
        层号直接闭包进去。v5 的签名是
        `forward(hidden_states, position_embeddings=None, attention_mask=None,
                 cache=None, **kw)`，我们只用前两个。
        """
        eng = self

        # q/k/v 合并成一次 GEMM 的权重（按层）。只在三个投影都是 `nn.Linear`、
        #   dtype 一致、bias 齐全时才合并 —— 量化权重（int8/自定义 Linear）走原路径。
        #   `_qkv_w[li] is None` 表示这一层不合并。
        self._qkv_w = []
        for layer in self.model.model.layers:
            a = layer.self_attn
            ok = (isinstance(a.q_proj, torch.nn.Linear)
                  and isinstance(a.k_proj, torch.nn.Linear)
                  and isinstance(a.v_proj, torch.nn.Linear)
                  and a.q_proj.bias is not None and a.k_proj.bias is not None
                  and a.v_proj.bias is not None
                  and a.q_proj.weight.dtype == a.k_proj.weight.dtype
                  == a.v_proj.weight.dtype)
            if self._fuse_qkv and ok:
                # `ok = (… is not None and …)` 这种写法不会把"bias 非空"的收窄带到
                #   后面（pyright 只看 if 条件本身的类型收窄），所以这里再判一次：
                #   运行时恒真（ok 已经查过），纯粹给类型检查看。
                qb, kb, vb = a.q_proj.bias, a.k_proj.bias, a.v_proj.bias
                assert qb is not None and kb is not None and vb is not None
                w = torch.cat([a.q_proj.weight.detach(), a.k_proj.weight.detach(),
                               a.v_proj.weight.detach()], dim=0)
                bb = torch.cat([qb.detach(), kb.detach(), vb.detach()], dim=0)
                parts = [a.q_proj.out_features, a.k_proj.out_features,
                         a.v_proj.out_features]
                self._qkv_w.append((w, bb, parts))
            else:
                self._qkv_w.append(None)

        def make_fwd(li: int):
            def fwd(self_attn, hidden_states, position_embeddings=None,
                    attention_mask=None, cache=None, **kw):   # noqa: ARG001
                from transformers.models.qwen2.modeling_qwen2 import (
                    apply_rotary_pos_emb)
                b, n, _ = hidden_states.shape
                shape = (b, n, -1, self_attn.head_dim)
                fused = eng._qkv_w[li]
                if fused is not None:
                    # 一次 (b·n, 896) × (896, 1152) 的 GEMM，取代三次
                    #   （q 896 / k 128 / v 128）。切片是 view（最后一维连续），
                    #   不额外拷数据。
                    w, bb, parts = fused
                    qs, ks_, vs = torch.nn.functional.linear(
                        hidden_states, w, bb).split(parts, dim=-1)
                    q = qs.view(shape).transpose(1, 2)
                    k = ks_.view(shape).transpose(1, 2)
                    v = vs.view(shape).transpose(1, 2)
                else:
                    q = self_attn.q_proj(hidden_states).view(shape).transpose(1, 2)
                    k = self_attn.k_proj(hidden_states).view(shape).transpose(1, 2)
                    v = self_attn.v_proj(hidden_states).view(shape).transpose(1, 2)
                if position_embeddings is not None:
                    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)

                pk, pv = eng.pool_k[li], eng.pool_v[li]
                ks, vs = eng._scales(li)

                # ⚠️ 走哪条分支必须由 hidden_states 的序列长度决定，**不能读 eng._qlen**。
                #   原因：`eng._qlen` 是"上一次 prefill/decode 设的值"，任何绕过
                #   `prefill()/decode()` 而直接调 `eng.model(...)` 的代码
                #   （比如自检里的 HF 参考实现、calibrate 的 warmup）都会带着
                #   陈旧值进来 —— 表现为
                #       RuntimeError: shape '[1, 5, -1]' is invalid
                #       for input of size 896
                #   （n=5 却进了 decode 分支，out 只有 1 个位置）。n 才是事实。
                if n == 1:
                    # decode：max_rows 行同时写一个 token（一次高级索引 = 一个 kernel）
                    rows = eng._active_rows
                    p = eng.pos[:rows, 0]
                    blk = eng.block_table[:rows, (p // eng.block_size).long()].long()
                    off = (p % eng.block_size).long()
                    kk, vv = k[:rows, :, 0, :], v[:rows, :, 0, :]
                    if pk.dtype == torch.int8:
                        assert ks is not None and vs is not None, "int8 池必须有 scale"
                        kk = torch.clamp((kk.float() / ks).round(), -127, 127).to(torch.int8)
                        vv = torch.clamp((vv.float() / vs).round(), -127, 127).to(torch.int8)
                    pk[blk, off] = kk
                    pv[blk, off] = vv
                    out = paged_decode(q[:, :, 0, :], pk, pv, eng.block_table,
                                       eng.seq[:rows], eng.block_size, eng.scale,
                                       ks if pk.dtype == torch.int8 else None,
                                       vs if pk.dtype == torch.int8 else None)
                    out = out.unsqueeze(2).transpose(1, 2)      # (rows,1,hq,d)
                else:
                    # prefill：**可以多行**（批量 prefill）——一次写完所有行的 KV，
                    # 然后 paged_prefill 一次算完 (rows, hq, n, d)。
                    #   写池**不能**逐行调 `write_tokens`：实测 16 行 × 24 层
                    #   = 384 次小 kernel 要 35.5 ms，占批量 prefill 的 29%
                    #   （`_p18_prefill_where.py`）。改成和 decode 分支同一种
                    #   advanced indexing：每层一个 kernel。
                    rows = b
                    starts = eng._pos0_rows[:rows]
                    posn = starts[:, None].long() + torch.arange(
                        n, device=q.device)[None, :]                   # (rows,n)
                    blk = eng.block_table[:rows].gather(
                        1, posn // eng.block_size).long()               # (rows,n)
                    off = posn % eng.block_size
                    kk, vv = k.transpose(1, 2), v.transpose(1, 2)       # (rows,n,hkv,d)
                    if pk.dtype == torch.int8:
                        assert ks is not None and vs is not None, "int8 池必须有 scale"
                        kk = torch.clamp((kk.float() / ks).round(), -127, 127).to(torch.int8)
                        vv = torch.clamp((vv.float() / vs).round(), -127, 127).to(torch.int8)
                    pk[blk, off] = kk
                    pv[blk, off] = vv
                    if pk.dtype == torch.int8:
                        # int8 池的 prefill 也走 Triton（`_paged_prefill_q8`）：
                        # 原来走 `gather_sdpa`（拼 dense + 显式 causal mask），
                        # 32k 上下文时 32 个 chunk 300 s 都跑不完（fp16 只要
                        # 4.6 s），int8 因此根本没法用在长上下文。
                        pos0 = starts.to(torch.int32)
                        length = (pos0 + n).to(torch.int32)
                        out = paged_prefill(q, pk, pv, eng.block_table, pos0,
                                            length, eng.block_size, eng.scale,
                                            k_scale=ks, v_scale=vs)
                    else:
                        # kernel 里 POS / LEN 是**指针**（按行取值），所以必须传张量。
                        # 传 Python int 会被 Triton 当成 int32 标量，报
                        #   Unsupported ptr type triton.language.int32 in `tl.load`
                        pos0 = starts.to(torch.int32)
                        length = (pos0 + n).to(torch.int32)
                        out = paged_prefill(q, pk, pv, eng.block_table, pos0,
                                            length, eng.block_size, eng.scale)
                    out = out.transpose(1, 2)                   # (rows,n,hq,d)
                # 两条分支到这里形状同为 (b, n, hq, d)：先并头再压平。
                #   ⚠️ 顺序不能反：必须 transpose 到 (b,n,hq,d) 再 reshape，
                #   直接 reshape 会把 (hq,n,d) 当成 (n,hq*d) → 头内维度全错位
                #   （这个错在 p5 里表现成"layer0 输出 0.217 vs 参考 0.0058"）。
                return self_attn.o_proj(out.reshape(b, n, -1)), None
            return fwd

        for li, layer in enumerate(self.model.model.layers):
            attn = layer.self_attn
            attn.forward = make_fwd(li).__get__(attn, type(attn))

    def unpatch(self) -> None:
        """撤掉分页版 attention，回到 HF 原实现。

        为什么要这个：自检里的"参考答案"必须走 **HF 原路径**，否则
        "分页 vs 原路径一致"就变成了"分页 vs 分页一致"，什么也没证明。
        而 patch 是写在实例字典上的（`attn.forward = ...`），
        所以 `del attn.__dict__["forward"]` 就能退回类上的原生实现。
        """
        for layer in self.model.model.layers:
            attn = layer.self_attn
            if "forward" in attn.__dict__:
                del attn.__dict__["forward"]

    def patch(self) -> None:
        """重新装上分页版 attention（幂等）。"""
        self._patch_attention()

    def _scales(self, li: int):
        """int8 时返回 `(k_scale, v_scale)`；fp16 返回 `(None, None)`。

        两个都是设备上的 `(n_kv_heads, head_dim)` fp32 张量（每头每通道）。
        **为什么不能是标量**：`scale = absmax/127`，一个标量覆盖整层会被
        离群通道撑爆（本模型 L8 实测 |K|max = 223、典型值 ~10 → 步长 1.75、
        正常值只剩 5 个量化格，attention 输出误差 17%、整句生成退化成
        「。。。。」；V 用 per-layer 往返 1.7%、per-channel 0.40%）。
        见 `_w18_iso.py` 的三段隔离。
        """
        if self.kv_dtype != "int8":
            return None, None
        if not self.quant.calibrated:
            raise RuntimeError(
                "int8 KV 还没标定：先调 engine.calibrate(prompt)（或给 --calib-prompt）")
        return self._k_scale_t[li], self._v_scale_t[li]

    # ------------------------------------------------------------- 池的搬运
    def copy_block(self, src: int, dst: int) -> None:
        """CoW 用：把一整块（所有层的 K 和 V）从 src 拷到 dst。"""
        if src == dst:
            return
        if not (0 <= src < self.nb and 0 <= dst < self.nb):
            raise IndexError(f"块号越界：{src} -> {dst}（池有 {self.nb} 块）")
        with torch.no_grad():
            for pk, pv in zip(self.pool_k, self.pool_v):
                pk[dst].copy_(pk[src])
                pv[dst].copy_(pv[src])

    def adopt_prefix(self, rid: int, tokens: list[int]) -> None:   # noqa: ARG002
        """前缀命中的钩子：真引擎里是 no-op（KV 已经在那些共享块里了）。"""
        return None

    # --------------------------------------------------------------- 主路径
    @torch.no_grad()
    def prefill(self, rid: int, chunk: list[int], start: int,
                blocks: list[int]) -> int:
        """喂 `chunk`（n 个 token，写到位置 start 起），返回最后位置的 argmax。"""
        n = len(chunk)
        if n <= 0:
            raise ValueError(f"prefill 的 chunk 不能为空（rid={rid}）")
        self._stage_row(0, blocks, start + n, tok=chunk[-1])
        input_ids = torch.tensor([chunk], dtype=torch.long, device=self.device)
        pos = torch.arange(start, start + n, dtype=torch.long,
                           device=self.device).view(1, n)
        self._qlen = n
        self._pos0 = start
        self._pos0_rows[0] = start
        self._active_rows = 1
        out = self.model(input_ids=input_ids, position_ids=pos, use_cache=False,
                         return_dict=True)
        return int(out.logits[0, -1, :].argmax().item())

    @torch.no_grad()
    def prefill_rows(self, rids: list[int], chunks: list[list[int]],
                     starts: list[int],
                     blocks_list: list[list[int]]) -> dict[int, int]:
        """批量 prefill：`rows` 行一起喂，返回每行最后位置的 argmax。

        为什么值得：prefill 是**算力受限**的，一行一次前向要读一整份权重
        （fp16 约 1 GB），多行一起喂就把这份读取摊掉了。同进程实测
        （`_p16_batch_sweep.py`）每次 prefill 约 56.7 ms，而 48 条请求串行
        prefill ≈ 2.7 s，占整段墙钟一半以上 —— 这是合批 decode 之外更大的那块。

        契约与 `prefill()` 相同，只多一条：**所有 chunk 必须等长**
        （`position_ids` 要是矩形；调度器按 chunk 长度分组后再调这里）。
        """
        rows = len(rids)
        if rows == 0:
            return {}
        if not (rows == len(chunks) == len(starts) == len(blocks_list)):
            raise ValueError("prefill_rows 的四个入参长度必须一致")
        if rows > self.max_rows:
            raise ValueError(f"prefill_rows 的 {rows} 行 > max_rows {self.max_rows}")
        n = len(chunks[0])
        if n <= 0:
            raise ValueError("prefill_rows 的 chunk 不能为空")
        if any(len(c) != n for c in chunks):
            raise ValueError("prefill_rows 要求所有 chunk 等长")
        for i in range(rows):
            self._stage_row(i, blocks_list[i], starts[i] + n, tok=chunks[i][-1])
        self._pos0_rows[:rows].copy_(torch.tensor(
            starts, dtype=torch.int32, device=self.device))
        input_ids = torch.tensor(chunks, dtype=torch.long, device=self.device)
        base = torch.tensor(starts, dtype=torch.long,
                            device=self.device).view(rows, 1)
        pos = base + torch.arange(n, dtype=torch.long,
                                  device=self.device).view(1, n)
        self._qlen = n
        self._pos0 = int(starts[0])
        self._active_rows = rows
        out = self.model(input_ids=input_ids, position_ids=pos, use_cache=False,
                         return_dict=True)
        toks = out.logits[:, -1, :].argmax(dim=-1).tolist()
        return {rid: int(t) for rid, t in zip(rids, toks)}

    @torch.no_grad()
    def decode(self, rids: list[int], toks: list[int], positions: list[int],
               blocks_list: list[list[int]]) -> dict[int, int]:
        """一步 decode：每行喂 1 个 token，返回 `{rid: 下一个 token}`。"""
        n = len(rids)
        if n == 0:
            return {}
        if not (n == len(toks) == len(positions) == len(blocks_list)):
            raise ValueError("decode 的四个入参长度必须一致")
        if n > self.max_rows:
            raise ValueError(f"一步 {n} 个请求 > max_rows {self.max_rows}")
        # 路由：挑"能装下 n 行的最小图"。没有图就退回 max_rows 行的 eager 路径。
        #   为什么要路由而不是统一按 max_rows 走：图的行数是形状，捕获时定死。
        #   只用一张 max_rows 图 ⇒ 1 行也要算满 16 行，同卡实测单行一步
        #   10.28 ms 对 5.20 ms（2.0 倍），等于白扔掉一半算力。
        size = self._graph_for(n)
        pad = self.max_rows if size is None else size
        # 一次拷完 pad 行（见 `_stage_many` 的注释：逐行是每步 240 次小 H2D）。
        self._stage_many(blocks_list, [p + 1 for p in positions], toks, n, pad)
        self._qlen = 1
        self._pos0 = 0
        self._active_rows = pad               # 由 _decode_once 兜底，这里写清意图
        if size is not None:
            self._graphs[size].replay()
        else:
            self._decode_once(rows=pad)
        out = self.tokbuf[:n, 0].tolist()
        return {rid: int(t) for rid, t in zip(rids, out)}

    def _decode_once(self, rows: int | None = None) -> None:
        # decode 一步的"形状契约"在这里定死，**不靠调用方先设好**。
        #   踩过的坑：int8 标定会先跑一次 prefill，prefill 把 `_active_rows` 设成 1；
        #   之后 `capture()` 直接用 `self.ids`（max_rows 行）捕获，而 patch 里的
        #   rows 取自 `_active_rows`=1 → 读 `seq[:1]` 却拿到 16 行的 q，报
        #       ValueError: seq 的元素数 1 少于行数 16
        #   fp16 没事，因为没标定、`_active_rows` 还是构造时的 max_rows。
        #   所以这三个值属于 "_decode_once 的前置条件"，必须由 _decode_once 自己保证。
        # `rows` 是这套契约的一部分：多尺寸图里每张图只算自己的行数。
        r = self.max_rows if rows is None else int(rows)
        if not 1 <= r <= self.max_rows:
            raise ValueError(f"_decode_once 的 rows={r} 超出 1..{self.max_rows}")
        self._qlen = 1
        self._pos0 = 0
        self._active_rows = r
        with torch.no_grad():
            out = self.decode_model(input_ids=self.ids[:r], position_ids=self.pos[:r],
                                    use_cache=False, return_dict=True)
            self.tokbuf[:r].copy_(out.logits[:, -1, :].argmax(dim=-1, keepdim=True))

    def _stage_scratch(self, n: int) -> None:
        """把前 `n` 行全部指向草稿块 —— 热身在图外真跑，不能拿真块当靶子。"""
        for i in range(n):
            self._stage_row(i, [self.scratch_block], 1, tok=0)

    def _graph_for(self, n: int) -> int | None:
        """能装下 `n` 行的最小图尺寸；没有可用的图返回 None。"""
        if not self._graphs:
            return None
        for s in sorted(self._graphs):
            if s >= n:
                return s
        return None

    def _stage_row(self, row: int, blocks: list[int], seq: int,
                   tok: int = 0) -> None:
        """把一行的块表 / 长度 / 输入 token 写进静态缓冲（形状不变）。"""
        if not blocks:
            raise ValueError(f"第 {row} 行的块表为空")
        if len(blocks) > self.max_blocks_per_row:
            raise ValueError(f"第 {row} 行需要 {len(blocks)} 块 > 上限 "
                             f"{self.max_blocks_per_row}（检查 block_size 与 max_model_len）")
        need = -(-int(seq) // self.block_size)
        if need > len(blocks):
            raise ValueError(f"第 {row} 行 seq={seq} 需要 {need} 块，只给了 {len(blocks)} 块"
                             "（调度器漏分配了）")
        src = torch.tensor(blocks[:len(blocks)], dtype=torch.int32, device=self.device)
        self.block_table[row, :len(blocks)].copy_(src)
        self.seq[row] = int(seq)
        self.ids[row, 0] = int(tok)
        self.pos[row, 0] = int(seq) - 1        # 当前 token 的绝对位置

    def _stage_many(self, blocks_list: list[list[int]], seqs: list[int],
                    toks: list[int], n: int, pad: int) -> None:
        """一次写 `pad` 行（前 `n` 行是真数据，其余用草稿块填充）。

        与逐行 `_stage_row` 等价，但把"每行 5 次小 H2D"换成"3 次大 H2D"：
        块表在 page-locked 的 `_bt_cpu` 上拼好整块再拷，`seq/ids/pos` 打包进
        一个 `(3, max_rows)` 缓冲一次拷完。正确性由 `decode()` 的路径统一走这里
        保证 —— 逐行的 `_stage_row` 仍保留给 prefill 的单行入口。
        """
        bt, sc = self._bt_np, self._sc_np
        # 填充行：整片先写草稿块（一次 numpy 广播，原来要 pad 次 fill_），
        #   seq=1（不是 0 —— l_i=0 会在 kernel 里除零），token/pos 都不参与输出。
        bt[:pad] = self.scratch_block
        sc[0, n:pad] = 1
        sc[1, n:pad] = 0
        sc[2, n:pad] = 0
        # 先把每行的块数收齐（顺手把校验做完），再把所有块铺平成一个连续
        #   数组：`np.fromiter` 走 C 层循环，比逐行 `np.array(blocks)` 快。
        lens = np.empty(n, dtype=np.int64)
        for i in range(n):
            blocks = blocks_list[i]
            seq = int(seqs[i])
            if not blocks:
                raise ValueError(f"第 {i} 行的块表为空")
            if len(blocks) > self.max_blocks_per_row:
                raise ValueError(f"第 {i} 行需要 {len(blocks)} 块 > 上限 "
                                 f"{self.max_blocks_per_row}（检查 block_size 与 max_model_len）")
            need = -(-seq // self.block_size)
            if need > len(blocks):
                raise ValueError(f"第 {i} 行 seq={seq} 需要 {need} 块，"
                                 f"只给了 {len(blocks)} 块（调度器漏分配了）")
            lens[i] = len(blocks)
        if n:
            flat = np.fromiter(itertools.chain.from_iterable(blocks_list[:n]),
                               dtype=np.int32)
            if lens.min() == lens.max():
                # 常见情形：每行块数相同（同上下文长度的批），一次 reshape 写回
                bt[:n, :int(lens[0])] = flat.reshape(n, int(lens[0]))
            else:
                off = 0
                for i in range(n):
                    w = int(lens[i])
                    bt[i, :w] = flat[off:off + w]
                    off += w
            sc[0, :n] = np.fromiter((int(s) for s in seqs[:n]), np.int32, n)
            sc[1, :n] = np.fromiter((int(t) for t in toks[:n]), np.int32, n)
            sc[2, :n] = sc[0, :n] - 1
        self.block_table[:pad].copy_(self._bt_cpu[:pad], non_blocking=True)
        self.seq[:pad].copy_(self._sc_cpu[0, :pad], non_blocking=True)
        self.ids[:pad, 0].copy_(self._sc_cpu[1, :pad], non_blocking=True)
        self.pos[:pad, 0].copy_(self._sc_cpu[2, :pad], non_blocking=True)

    # ------------------------------------------------------------- CUDA Graph
    @staticmethod
    def default_graph_sizes(max_rows: int) -> tuple[int, ...]:
        """默认按 1/2/4/8/…/max_rows 各捕获一张（与 vLLM 的 `5/5` 同一个思路）。

        取 2 的幂而不是每一个行数：内存和捕获时间都省，而路由规则是
        "最小能装下的尺寸"，最坏情况也只浪费不到 2 倍的算力。
        """
        sizes, s = [], 1
        while s < max_rows:
            sizes.append(s)
            s *= 2
        sizes.append(max_rows)
        return tuple(sizes)

    def capture(self, sizes: "tuple[int, ...] | list[int] | None" = None) -> None:
        """把 decode 一步按若干行数分别捕获成图。

        必须同时满足三条，否则 replay **不报错但算错**：
          1. 每张图的行数固定（填充行走草稿块）；
          2. 进图张量地址不变（`block_table/seq/ids/pos/tokbuf` 都是构造时分配的）；
          3. 没有形状依赖（`seq` 只作为值参与运算，不参与 reshape）。

        多尺寸的代价是每张图各占一份显存（本模型约 20 MB/张）与捕获时间
        （每张一次热身 + 一次捕获），换来的是"不再拿 max_rows 当所有批量的下限"。
        """
        if self._graphs:
            return
        if self.device.type != "cuda":
            raise RuntimeError(f"CUDA Graph 只能在 cuda 上捕获，当前 {self.device}")
        require_triton()
        want = tuple(sorted(set(int(s) for s in
                                (sizes if sizes is not None
                                 else self.default_graph_sizes(self.max_rows)))))
        if not want:
            raise ValueError("capture() 的 sizes 不能为空")
        bad = [s for s in want if not 1 <= s <= self.max_rows]
        if bad:
            raise ValueError(f"capture() 的尺寸 {bad} 超出 1..{self.max_rows}")
        for s in want:
            for _ in range(3):        # 热身：Triton JIT 必须在捕获之前完成
                self._stage_scratch(s)   # 热身会在图外真跑，只能写草稿块
                self._decode_once(rows=s)
            torch.cuda.synchronize()
            # 捕获前的形状自检：图里的行数在捕获那一刻定死，若此时 `_active_rows`
            # 不是 s，捕获出来的图只算部分行，replay 时不报错但结果全错。
            # （int8 标定会留下 _active_rows=1，这个断言就是为了不再靠记忆。）
            if self._active_rows != s:
                raise RuntimeError(
                    f"捕获 {s} 行图前 _active_rows={self._active_rows} != {s}；"
                    "图会只算部分行且 replay 不报错")
            g = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g):
                    self._decode_once(rows=s)
            except Exception as exc:                    # noqa: BLE001
                raise RuntimeError(
                    f"捕获 {s} 行图失败。先检查：所有张量地址是否固定、"
                    "有没有形状依赖、有没有主机同步。"
                    f"\n  原始错误：{type(exc).__name__}: {exc}") from exc
            torch.cuda.synchronize()
            self._graphs[s] = g

    @staticmethod
    def wide_graph_sizes(max_rows: int, step_high: int = 32) -> tuple[int, ...]:
        """1,2,4,...,64，再每 16 行到 256，之后每 `step_high` 行一张，最后补 max_rows。

        比 `default_graph_sizes`（只用 2 的幂）细一档：192 行会被路由到 256 的图、
        白算 64 行（§0.6 记过这个坑，>2 倍浪费）。代价是图张数与显存/捕获时间。
        """
        out: list[int] = []
        s = 1
        while s <= min(64, max_rows):
            out.append(s)
            s *= 2
        x = (out[-1] if out else 0) + 16
        while x <= min(256, max_rows):
            out.append(x)
            x += 16
        x = out[-1] if out else 0
        while x + step_high <= max_rows:
            x += step_high
            out.append(x)
        if max_rows not in out:
            out.append(max_rows)
        return tuple(sorted(set(out)))

    def enable_compile_decode(self) -> None:
        """把 decode 一步换成 inductor 编过的版本（prefill 仍是 eager）。

        图的顺序是硬约束：**先编译、再捕获**。图捕获的是当时那串 kernel，
        先捕获再换入口，回放的还是旧的（而且旧图还占着显存），所以这里顺手
        清空 `_graphs`，调用方必须重新 `capture()`。

        为什么只编 decode：prefill 的序列长度每条请求都不同，`dynamic=False`
        会按长度重编（每次几十秒）；decode 只有 1/2/4/…/max_rows 这几种形状，
        编一次（每形状一次）就能一直用。实测收益约 10%（见 `_p1_gpu_opt.py`：
        9.44 ms → 8.55 ms）。
        """
        if self.device.type != "cuda":
            raise RuntimeError(
                f"torch.compile 只在 cuda 上验证过，当前 {self.device}")
        if self.decode_model is not self.model:
            return                       # 已经编过，重复调用没有副作用
        # 多尺寸图每个尺寸各编一次：dynamo 默认 recompile_limit=8，图一多就顶到上限、
        # 超出的尺寸静默退回 eager（`_p22_limit.py` 记过这个坑，会被误当成"图变慢"）。
        cfg = torch._dynamo.config                      # pyright: ignore[reportPrivateImportUsage]
        cfg.recompile_limit = max(int(cfg.recompile_limit), 64)
        cfg.cache_size_limit = max(int(cfg.cache_size_limit), 64)
        self.decode_model = torch.compile(  # pyright: ignore[reportAttributeAccessIssue]
            self.model, mode="default", dynamic=False, fullgraph=False)
        self._graphs.clear()

    def enable_fp8(self, layers: bool = True, head: bool = True) -> int:
        """把层内线性层 / LM head 换成 fp8（e4m3）权重 + fp8 激活。

        返回替换掉的 `nn.Linear` 个数。顺序约束与 `enable_compile_decode` 一样：
        **先 fp8、再 compile、最后 capture**。fp8 会动模块结构，编过的图与
        inductor 的缓存都对不上，所以这里把两者都清掉，调用方必须重新走一遍。

        收益来源（`_p53_fp8_gemm.py`，512 行实测）：GEMM 24.4 → 48.1 TFLOP/s
        （1.97×），其中 LM head 5.76 → 2.83 ms 是单笔最大的一项。
        """
        from fp8_linear import Fp8Linear, quantize_linear

        if self.device.type != "cuda":
            raise RuntimeError(f"fp8 只在 cuda 上验证过，当前 {self.device}")
        done = 0
        if layers:
            # 已经合并过 q/k/v 的 fp16 权重必须作废，否则走的还是老路径。
            self._qkv_w = [None] * len(self.model.model.layers)
            done += quantize_linear(self.model.model, recursive=True)
        if head and isinstance(self.model.lm_head, torch.nn.Linear):
            self.model.lm_head = Fp8Linear(self.model.lm_head)
            done += 1
        # 结构变了：编过的入口与已捕获的图都不能再用。
        self.decode_model = self.model
        self._graphs.clear()
        return done

    @torch.no_grad()
    def calibrate_int8(self, prompt: list[int], alpha: float = 0.5) -> dict[str, torch.Tensor]:
        """跑一条真实 prompt，收每层 Linear 输入的逐通道 absmax → SmoothQuant 平滑 scale。

        必须在 `enable_int8` **之前**调用（量化之后 Linear 已经换成 int8 模块，
        hook 收到的是量化过的入口，标定就失去意义了）。
        """
        from int8_linear import collect_input_max, smooth_scales

        store: dict[str, torch.Tensor] = {}
        handles = collect_input_max(self.model.model, store)
        # 用池尾部的真块做标定：草稿块只有 16 格，长 prompt 会在里面互相覆盖，
        # 注意力读出来的东西和真实请求差得远，统计量就偏了。标定发生在服务启动前，
        # 池尾这几块此时一定是空闲的。
        need = -(-(len(prompt) + 16) // self.block_size)
        blocks = list(range(self.num_blocks - need, self.num_blocks))
        try:
            self.prefill(0, prompt, 0, blocks)
        finally:
            for h in handles:
                h.remove()
        return smooth_scales(self.model.model, store, alpha=alpha)

    def enable_int8(self, layers: bool = True, head: bool = True,
                    keep: tuple[str, ...] = ("o_proj", "down_proj"),
                    smooth: dict[str, torch.Tensor] | None = None) -> int:
        """把层内线性层 / LM head 换成 int8 W8A8（权重 int8 + 每 token 激活 int8）。

        返回替换掉的 `nn.Linear` 个数。顺序约束与 fp8 一样：**先 int8、再
        compile、最后 capture**；结构变了，编过的入口与已捕获的图都作废。

        `keep` 是保留 fp16 的子模块名。默认留 `o_proj`/`down_proj`，两条都有实测
        依据：`down_proj` 是精度最敏感的一项（只量化它 top-1 就掉到 85.9%，见
        `_p70_int8_search.py`），`o_proj` 换成 int8 反而更慢（0.032 → 0.071 ms，
        量化 kernel 的开销吃掉 GEMM 的收益，见 `_p74_int8_prof.py`）。

        速度（`_p74_int8_prof.py`，512 行，两 kernel = 行量化 + GEMM 合计对 fp16）：
        qkv 1.25×、gate 1.60×、head **2.79×**（5.495 → 1.971 ms）。
        """
        from int8_linear import Int8Linear, quantize_linear

        if self.device.type != "cuda":
            raise RuntimeError(f"int8 只在 cuda 上验证过，当前 {self.device}")
        done = 0
        if layers:
            # 合并过的 fp16 q/k/v 权重作废，否则走的还是老路径。
            self._qkv_w = [None] * len(self.model.model.layers)
            done += quantize_linear(self.model.model, recursive=True,
                                    skip=keep, smooth=smooth)
        if head and isinstance(self.model.lm_head, torch.nn.Linear):
            self.model.lm_head = Int8Linear(self.model.lm_head)
            done += 1
        self.decode_model = self.model
        self._graphs.clear()
        return done

    @property
    def graph_sizes(self) -> tuple[int, ...]:
        """已捕获的图都覆盖多少行（升序）。"""
        return tuple(sorted(self._graphs))

    @property
    def graph_active(self) -> bool:
        return bool(self._graphs)

    # ---------------------------------------------------------------- 量化
    @torch.no_grad()
    def calibrate(self, prompt: list[int], margin: float = 1.0) -> None:
        """用一条真实 prompt 标定 int8 KV 的 scale（在线标定）。

        粒度：**K 和 V 都是每头每通道**（各 `hkv × head_dim` 个 scale）。
        必须细到通道级是实测结论：`scale = absmax/127`，只要某一维有离群值，
        该维步长就被撑大、正常值只剩几个量化格。本模型 L8 的 |K|max = 223
        而典型值 ~10 —— per-layer 标量时步长 1.75、attention 输出误差 17%、
        整句生成退化成「。。。。」；per-channel 后降到 1% 量级。

        ⚠️ **标定样本的长度比粒度更重要**。`_w20_gran.py` 的四象限实测
        （三条未参与标定的 prompt 取最差）：

            标定量    粒度        K          V        最大截断率
            10 tok   per-layer   7.39%      1.73%      —
            10 tok   per-chan     2.65%     11.04%     13.41%   ← V 被低估
            200 tok  per-chan     0.75%      1.49%      1.12%

        短样本下 per-channel 会把 V 的某些通道估小、撞上 ±127 钳位，反而
        比 per-layer 更差；把 `margin` 抬到 1.5 只能救 K（2.65→0.72%），
        V 仍是 4.67%。所以：**样本要够长**，`margin` 只当兜底。

        步骤：临时换一套 fp16 池 → 跑一遍 prefill → 读每层 K/V 的 absmax →
        丢掉 fp16 池、换回 int8 池。用临时池是为了**绝不出现"int8 池里躺着
        fp16 数据"这种脏状态**。
        """
        if self.quant.dtype != "int8":
            raise RuntimeError("只有 kv_dtype='int8' 才需要标定")
        if not prompt:
            raise ValueError("标定用的 prompt 不能为空")
        if margin < 1.0:
            raise ValueError(f"margin 必须 ≥ 1.0（收到 {margin}）")
        if len(prompt) < calib_text.MIN_TOKENS_HINT:
            print(f"  ⚠️ 标定样本只有 {len(prompt)} token（建议 ≥ "
                  f"{calib_text.MIN_TOKENS_HINT}）：per-channel 的 absmax 会被低估，"
                  "真实数据撞到 ±127 钳位时误差会明显变大（实测 10 token 标定时 "
                  "V 的误差 11%、截断率 13%）。用 --calib-prompt 或 margin 兜底。")
        # 标定必须在**未量化**的池上跑：拿 int8 池标定等于自己标自己（absmax 已经被
        # 上一轮的 scale 截断过）。所以先切回 fp16 建池、灌一条校准 prompt 跑一次
        # prefill，再在 finally 里切回 int8 重建池。
        self.kv_dtype = "fp16"
        self.pool_k, self.pool_v = self._make_pools()
        try:
            need = -(-len(prompt) // self.block_size)
            if need > self.num_blocks:
                raise ValueError(f"标定 prompt 需要 {need} 块 > 池 {self.num_blocks} 块")
            self.prefill(0, prompt, 0, list(range(need)))
            k_max, v_max = [], []
            for li in range(self.num_layers):
                k = self.pool_k[li][:need].float()          # (need, bs, hkv, d)
                v = self.pool_v[li][:need].float()
                # 只对"块 × 块内位置"这两维 reduce，保留 (hkv, d)
                kc = k.abs().flatten(0, 1).amax(dim=0)
                vc = v.abs().flatten(0, 1).amax(dim=0)
                k_max.append([float(x) for x in kc.reshape(-1).tolist()])
                v_max.append([float(x) for x in vc.reshape(-1).tolist()])
            # 截断率必须**真的量一遍**：`quantize_kv` 的默认值是 0，直接沿用
            # 就等于打印一个没人算过的 0（那是最难查的那种"漂亮数字"）。
            # 这里用刚标出来的 scale 在同一批数据上统计一遍，成本是 24 次
            # 只读遍历（几毫秒）。
            clip_n, clip_d = 0, 0
            for li in range(self.num_layers):
                k = self.pool_k[li][:need].float()
                v = self.pool_v[li][:need].float()
                ksv = torch.tensor(k_max[li], dtype=torch.float32,
                                   device=self.device).clamp_min(
                                       self.quant.scale_floor * 127.0) * margin / 127.0
                vsv = torch.tensor(v_max[li], dtype=torch.float32,
                                   device=self.device).clamp_min(
                                       self.quant.scale_floor * 127.0) * margin / 127.0
                ksv = ksv.view(1, 1, self.n_kv_heads, self.head_dim)
                vsv = vsv.view(1, 1, self.n_kv_heads, self.head_dim)
                clip_n += int((k.abs() / ksv > 127.5).sum().item())
                clip_n += int((v.abs() / vsv > 127.5).sum().item())
                clip_d += k.numel() + v.numel()
        finally:
            # 丢掉标定用的 fp16 池，回到 int8 池（`_make_pools` 只看 self.kv_dtype）
            self.pool_k, self.pool_v = [], []
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self.kv_dtype = "int8"
            self.pool_k, self.pool_v = self._make_pools()
        self.quant.calibrate(k_max, v_max, clip_n / max(1, clip_d), margin=margin)
        want = self.n_kv_heads * self.head_dim
        if self.quant.channels != want:
            raise RuntimeError(
                f"标定出来的通道数 {self.quant.channels} != "
                f"n_kv_heads*head_dim = {want}")
        self._k_scale_t = [
            torch.tensor(self.quant.k_scale_flat(li), dtype=torch.float32,
                         device=self.device).view(self.n_kv_heads, self.head_dim)
            for li in range(self.num_layers)]
        self._v_scale_t = [
            torch.tensor(self.quant.v_scale_flat(li), dtype=torch.float32,
                         device=self.device).view(self.n_kv_heads, self.head_dim)
            for li in range(self.num_layers)]
