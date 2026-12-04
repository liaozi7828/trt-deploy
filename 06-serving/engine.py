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

import torch

import calib_text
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

        self._qlen = 1
        self._pos0 = 0
        self._active_rows = self.max_rows
        # 多尺寸图：`{行数: 图}`。单张图的形状在捕获时定死，所以"1 行也要按
        # max_rows 行算"是单图方案的固有浪费 —— 同卡同负载实测，单行一步
        # 16 行图 10.28 ms、1 行图 5.20 ms（2.0 倍）。vLLM 启动日志里那句
        # `Capturing CUDA graphs (decode, FULL): 5/5` 就是同一件事。
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._patch_attention()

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
                    # prefill（一次只跑一行）：整段写池，再按块读回来算
                    write_tokens(pk, pv, eng.block_table, 0, eng._pos0,
                                 k[0].transpose(0, 1), v[0].transpose(0, 1),
                                 eng.block_size, ks, vs)
                    if pk.dtype == torch.int8:
                        out = gather_sdpa(q, pk, pv, eng.block_table, eng.seq[:1],
                                          eng.block_size, eng.scale, ks, vs)
                    else:
                        # kernel 里 POS / LEN 是**指针**（按行取值），所以必须传张量。
                        # 传 Python int 会被 Triton 当成 int32 标量，报
                        #   Unsupported ptr type triton.language.int32 in `tl.load`
                        pos0 = torch.tensor([eng._pos0], dtype=torch.int32,
                                            device=q.device)
                        length = torch.tensor([eng._pos0 + n], dtype=torch.int32,
                                              device=q.device)
                        out = paged_prefill(q, pk, pv, eng.block_table, pos0,
                                            length, eng.block_size, eng.scale)
                    out = out.transpose(1, 2)                   # (1,n,hq,d)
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
        # 路由：挑"能装下 n 行的最小图"。没有图就退回 max_rows 行的 eager 路径。
        #   为什么要路由而不是统一按 max_rows 走：图的行数是形状，捕获时定死。
        #   只用一张 max_rows 图 ⇒ 1 行也要算满 16 行，同卡实测单行一步
        #   10.28 ms 对 5.20 ms（2.0 倍），等于白扔掉一半算力。
        size = self._graph_for(n)
        pad = self.max_rows if size is None else size
        for i in range(pad):
            if i < n:
                self._stage_row(i, blocks_list[i], positions[i] + 1, tok=toks[i])
            else:
                # 填充行：写草稿块（不污染真数据）+ seq=1（避免 l_i=0 除零）
                self._stage_row(i, [self.scratch_block], 1, tok=0)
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
            out = self.model(input_ids=self.ids[:r], position_ids=self.pos[:r],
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
