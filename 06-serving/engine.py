"""engine.py —— 把 Qwen2.5 接到分页 KV 池上（torch / GPU 侧薄封装）。

⚠️ **这个文件没有在本机 GPU 上跑过**（开发沙箱访问不到 WSL 的显卡）。
   所有调度/记账逻辑都在 `sched.py` / `runtime.py`（20 个单测全绿），
   这里只负责"把 token 变成概率"和"把 KV 写进正确的块"。
   上 GPU 后第一件事请跑 `python _selftest_kernel.py`：它用纯 torch 的
   `gather_sdpa` 当参照答案，逐 token 对拍 Triton kernel 的输出。

四个约定（改了会**静默**出错，不是崩）：
  1. **写入位置 = 当前 KV 长度**：prefill 写 `[start, start+n)`，decode 写
     `[num_computed]`。这个数由 `sched.py` 算好传进来。
  2. **注意力读长度 = 写完之后的长度**（含刚写进去的 token）。
  3. **prefill 永远返回一个 token**（最后一个位置的 argmax），哪怕这次只是
     一个 chunk —— 调度器用 `num_computed` 判断该不该采信（`sched.py:344`）。
  4. **decode 永远按 `max_rows` 行算**（不足的行用草稿块填充）。图的 batch
     维度必须在捕获时定死，否则 replay 的 grid 对不上。
"""

from __future__ import annotations

import torch

import kvquant
from paged_attn import (gather_sdpa, paged_decode, paged_prefill, require_triton,
                        write_tokens)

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
                 attn_implementation: str = "sdpa") -> None:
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
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_path), local_files_only=True, torch_dtype=torch_dtype,
            attn_implementation=attn_implementation).to(self.device).eval()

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
        self.kv_dtype = "fp16"

        self.quant = kvquant.KvQuantConfig(kv_dtype)
        self.nb = self.num_blocks + 1                 # +1 = 草稿块
        self.scratch_block = self.num_blocks
        self.pool_k, self.pool_v = self._make_pools(torch_dtype)

        max_pos = int(getattr(cfg, "max_position_embeddings", 4096))
        self.max_blocks_per_row = min(
            max(1, -(-max_pos // self.block_size)), self.num_blocks)
        self.block_table = torch.zeros((self.max_rows, self.max_blocks_per_row),
                                       dtype=torch.int32, device=self.device)
        self.seq = torch.ones((self.max_rows,), dtype=torch.int32, device=self.device)
        self.ids = torch.zeros((self.max_rows, 1), dtype=torch.long, device=self.device)
        self.pos = torch.zeros((self.max_rows, 1), dtype=torch.long, device=self.device)
        self.tokbuf = torch.zeros((self.max_rows, 1), dtype=torch.long, device=self.device)

        self._qlen = 1
        self._pos0 = 0
        self._active_rows = self.max_rows
        self._graph = None
        self._patch_attention()

    # ------------------------------------------------------------------ 池
    def _make_pools(self, torch_dtype: torch.dtype):
        dtype = torch.int8 if self.kv_dtype == "int8" else torch_dtype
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

        def make_fwd(li: int):
            def fwd(self_attn, hidden_states, position_embeddings=None,
                    attention_mask=None, cache=None, **kw):   # noqa: ARG001
                from transformers.models.qwen2.modeling_qwen2 import (
                    apply_rotary_pos_emb)
                b, n, _ = hidden_states.shape
                shape = (b, n, -1, self_attn.head_dim)
                q = self_attn.q_proj(hidden_states).view(shape).transpose(1, 2)
                k = self_attn.k_proj(hidden_states).view(shape).transpose(1, 2)
                v = self_attn.v_proj(hidden_states).view(shape).transpose(1, 2)
                if position_embeddings is not None:
                    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)

                pk, pv = eng.pool_k[li], eng.pool_v[li]
                ks, vs = eng._scales(li)

                if eng._qlen == 1:
                    # decode：max_rows 行同时写一个 token（一次高级索引 = 一个 kernel）
                    rows = eng._active_rows
                    p = eng.pos[:rows, 0]
                    blk = eng.block_table[:rows, (p // eng.block_size).long()].long()
                    off = (p % eng.block_size).long()
                    kk, vv = k[:rows, :, 0, :], v[:rows, :, 0, :]
                    if pk.dtype == torch.int8:
                        kk = torch.clamp((kk.float() / ks).round(), -127, 127).to(torch.int8)
                        vv = torch.clamp((vv.float() / vs).round(), -127, 127).to(torch.int8)
                    pk[blk, off] = kk
                    pv[blk, off] = vv
                    out = paged_decode(q[:, :, 0, :], pk, pv, eng.block_table,
                                       eng.seq[:rows], eng.block_size, eng.scale,
                                       ks if pk.dtype == torch.int8 else None,
                                       vs if pk.dtype == torch.int8 else None)
                    out = out.unsqueeze(2)
                else:
                    # prefill（一次只跑一行）：整段写池，再按块读回来算
                    write_tokens(pk, pv, eng.block_table, 0, eng._pos0,
                                 k[0].transpose(0, 1), v[0].transpose(0, 1),
                                 eng.block_size, ks, vs)
                    if pk.dtype == torch.int8:
                        out = gather_sdpa(q, pk, pv, eng.block_table, eng.seq[:1],
                                          eng.block_size, eng.scale, ks, vs)
                    else:
                        pos0 = torch.tensor([eng._pos0], dtype=torch.int32,
                                            device=q.device)
                        out = paged_prefill(q, pk, pv, eng.block_table, pos0,
                                            eng._pos0 + n, eng.block_size, eng.scale)
                    out = out.transpose(1, 2)
                return self_attn.o_proj(out.reshape(b, n, -1)), None
            return fwd

        for li, layer in enumerate(self.model.model.layers):
            attn = layer.self_attn
            attn.forward = make_fwd(li).__get__(attn, type(attn))

    def _scales(self, li: int):
        """int8 时返回 (k_scale, v_scale) 标量；fp16 返回 (None, None)。"""
        if self.kv_dtype != "int8":
            return None, None
        if not self.quant.calibrated:
            raise RuntimeError(
                "int8 KV 还没标定：先调 engine.calibrate(prompt)（或给 --calib-prompt）")
        return self.quant.k_scale[li], self.quant.v_scale[li]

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
        self._active_rows = 1
        out = self.model(input_ids=input_ids, position_ids=pos, use_cache=False,
                         return_dict=True)
        return int(out.logits[0, -1, :].argmax().item())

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
        for i in range(self.max_rows):
            if i < n:
                self._stage_row(i, blocks_list[i], positions[i] + 1, tok=toks[i])
            else:
                # 填充行：写草稿块（不污染真数据）+ seq=1（避免 l_i=0 除零）
                self._stage_row(i, [self.scratch_block], 1, tok=0)
        self._qlen = 1
        self._pos0 = 0
        self._active_rows = self.max_rows
        if self._graph is not None:
            self._graph.replay()
        else:
            self._decode_once()
        out = self.tokbuf[:n, 0].tolist()
        return {rid: int(t) for rid, t in zip(rids, out)}

    def _decode_once(self) -> None:
        with torch.no_grad():
            out = self.model(input_ids=self.ids, position_ids=self.pos,
                             use_cache=False, return_dict=True)
            self.tokbuf.copy_(out.logits[:, -1, :].argmax(dim=-1, keepdim=True))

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

    # ------------------------------------------------------------- CUDA Graph
    def capture(self) -> None:
        """把 decode 一步捕获成一张图。

        必须同时满足三条，否则 replay **不报错但算错**：
          1. 每次都是 `max_rows` 行（填充行走草稿块）；
          2. 进图张量地址不变（`block_table/seq/ids/pos/tokbuf` 都是构造时分配的）；
          3. 没有形状依赖（`seq` 只作为值参与运算，不参与 reshape）。
        """
        if self._graph is not None:
            return
        if self.device.type != "cuda":
            raise RuntimeError(f"CUDA Graph 只能在 cuda 上捕获，当前 {self.device}")
        require_triton()
        for _ in range(3):            # 热身：Triton JIT 必须在捕获之前完成
            self._decode_once()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(g):
                self._decode_once()
        except Exception as exc:                        # noqa: BLE001
            raise RuntimeError(
                "捕获失败。先检查：所有张量地址是否固定、有没有形状依赖、"
                f"有没有主机同步。\n  原始错误：{type(exc).__name__}: {exc}") from exc
        torch.cuda.synchronize()
        self._graph = g

    @property
    def graph_active(self) -> bool:
        return self._graph is not None

    # ---------------------------------------------------------------- 量化
    @torch.no_grad()
    def calibrate(self, prompt: list[int]) -> None:
        """用一条真实 prompt 标定 int8 KV 的 per-layer scale（在线标定）。

        步骤：临时换一套 fp16 池 → 跑一遍 prefill → 读每层 K/V 的 absmax →
        丢掉 fp16 池、换回 int8 池。用临时池是为了**绝不出现"int8 池里躺着
        fp16 数据"这种脏状态**。
        """
        if self.quant.dtype != "int8":
            raise RuntimeError("只有 kv_dtype='int8' 才需要标定")
        if not prompt:
            raise ValueError("标定用的 prompt 不能为空")
        self.kv_dtype = "fp16"
        self.pool_k, self.pool_v = self._make_pools(torch.float16)
        try:
            need = -(-len(prompt) // self.block_size)
            if need > self.num_blocks:
                raise ValueError(f"标定 prompt 需要 {need} 块 > 池 {self.num_blocks} 块")
            self.prefill(0, prompt, 0, list(range(need)))
            k_max, v_max = [], []
            for li in range(self.num_layers):
                k = self.pool_k[li][:need].float()
                v = self.pool_v[li][:need].float()
                k_max.append(float(k.abs().max().item()))
                v_max.append(float(v.abs().max().item()))
        finally:
            # 丢掉标定用的 fp16 池，回到 int8 池（`_make_pools` 按 kv_dtype 选 dtype）
            self.pool_k, self.pool_v = [], []
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self.kv_dtype = "int8"
            self.pool_k, self.pool_v = self._make_pools(torch.float16)
        self.quant.calibrate(k_max, v_max)
