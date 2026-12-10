# p6 · 手写 LLM serving（分页 KV + 连续批处理 + CUDA Graph + int8 KV）

把 p5 里那些"离线 benchmark 脚本"做成**一个有 HTTP 接口、有调度器、有指标、能容器化的服务**。
八个缺口（下文第 6 节）全部落在这里。

- 模型：`Qwen2.5-0.5B-Instruct`（494 M 参数，fp16 权重 942 MB，12 KB KV/token）
- 硬件：RTX 5060 Laptop 8 GB（26 SM，实测带宽 334 GB/s、fp16 算力 75 TFLOPS）
- 环境：Python 3.14.4 · torch 2.11.0+cu128 · triton 3.6.0 · fastapi 0.165.0

---

## 0. 主线：从 profiling 出发，一步步优化到最终数字

五步：**profile → 判定瓶颈 → GPU 优化 → 调度优化 → 同一份负载上验证**。每一步都
先量再改，最后用同一次运行做对照。三个脚本：

```bash
PY=~/.venvs/torch/bin/python
M=~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775
$PY _p0_profile.py --model "$M"    # 第 1、2 步：profile 未优化路径 + 判定瓶颈
$PY _p1_gpu_opt.py --model "$M"    # 第 3 步：按判定做 GPU 优化（图 / 融合）
$PY _p2_sched.py   --model "$M"    # 第 4、5 步：调度逐级优化 + 同一份负载上验收
```

三个脚本的原始输出留在 `data/profile_baseline.json`、`data/gpu_opt.json`、
`data/sched_opt.json`（§0.1 到 §0.5 的所有数字都出自这三份，改脚本后可直接重跑对照）。

### 0.1 profile：时间花在哪（`_p0_profile.py`）

这台机器的 **CUPTI 不可用**（`CUPTI_ERROR_INVALID_DEVICE`，torch.profiler 的 CUDA
activity 拿到 0 个事件），读不到每个 kernel 的 GPU 时间。所以用三条互相独立的
证据交叉：

1. **CPU 侧算子表**：只统计派发（`activities=[CPU]`），CUPTI 坏不坏都能拿；
2. **阶段墙钟**：prefill / decode 各自同步计时的中位数；
3. **图消融**：同一段 decode 先 eager 再捕获 CUDA Graph。图消掉的正是"每次调用的
   固定成本"，于是 `eager − graph` 就是可归因给启动的时间上界，`graph` 那部分才是
   GPU 真正在算（仍是上界，图里还有 kernel 间隙）。

| 阶段 | 墙钟 | ATen 调用/步 | CPU 派发 | 上图后 | 启动占比 | GPU 利用率 |
|---|---|---|---|---|---|---|
| prefill 512 token | **39.99 ms** | 4653 | 32.53 ms | 不适用 | 不适用 | 不适用 |
| decode 16 行 | **23.07 ms** | 5049 | 18.53 ms | **10.32 ms** | **55.3%** | **43.0%** |
| decode 1 行 | **22.30 ms** | 5051 | 17.72 ms | **8.05 ms** | **63.9%** | **21.3%** |

**判定**：不是 kernel 内部算得慢，是**五千次调用把 CPU 占死了**——单行 decode 时
GPU 只有 21.3% 的时间在干活，另外 79% 在等命令。这一条决定了下一步该用图，而不是
去写 kernel。prefill 里排第一的是 `aten::copy_`（181 次、13.5 ms，全部是往分页池里
写 KV），第二是 `aten::_local_scalar_dense`（2 次、4.7 ms——就是 `argmax().item()`
的同步等待）。

### 0.2 GPU 优化：先上图，再减算子（`_p1_gpu_opt.py`）

| arm | 一步 | 相对 eager | 结果与 eager 的关系 |
|---|---|---|---|
| eager | 21.6–23.0 ms | 1.00× | 基准（但它自己跑两遍也不一样，见 §0.5） |
| + CUDA Graph（多尺寸） | **9.39–9.44 ms** | **2.29–2.45×** | 差异落在 eager 自己的噪声带里 |
| + compile 融合后再上图 | **8.47–8.55 ms** | **2.53–2.72×** | 同上 |

（两次独立运行的范围：单次进程内的相对关系稳定，跨运行的绝对值会漂 5% 上下，
所以只报同一次运行里的比值。）

图是"启动占比 55%–64%"的直接答案；图之后还剩 8.5 ms，5000 个算子之间的间隙仍在
（每个约 1 µs，合计就是毫秒级），所以第二把工具是**把算子变少**——`torch.compile`
会把 RMSNorm / RoPE / SiLU-gate / 残差加这些 elementwise 链融掉，再捕获进图，又拿
10%。**没有为单个算子手写 kernel**：profile 里耗时最高的算子也只占 10% 以内，按
"低于 2% 不值得动"的同一把尺子，这里该做的是减少数量而不是优化单个；
分页 attention 的 Triton kernel 本来就在图里（见 §4.1 与自检第 6 节）。

### 0.3 调度侧 profile：GPU 在等谁（`_p2_sched.py` 的 L0）

同一份负载（48 条、prompt 256、输出 64、max_running 16、全部同时到达）下，
L0（wave 准入 + eager）的 **GPU 利用率只有 50.4%**，每步在 `step_once()` 里花
30.9 ms——一半时间在等 CPU 发命令，一半在 GPU 上。这就是"GPU 算力过剩、调度
提交不及时"的直接证据，值得动的是**调度**而不是算子。

### 0.4 调度优化 + 最终对照（同一次运行、同一份负载）

每一级只改一个变量，全部在同一个进程、同一个引擎、同一批请求上跑：

| 级别 | tok/s | 相对上一级 | TTFT p50 / p99 | ITL p50 | 步数 | GPU 利用率 | 前缀命中 |
|---|---|---|---|---|---|---|---|
| L0 基线（wave + eager） | 472.7 | — | 2559 / 4902 ms | 24.20 ms | 205 | 50.4% | 0 |
| L1 +CUDA Graph | **871.4** | **1.84×** | 1542 / 2881 ms | **10.14 ms** | 205 | 66.6% | 0 |
| L2 +continuous batching | 840.1 | −3.6% | 1676 / 3005 ms | 10.52 ms | **199** | 66.0% | 0 |
| L3 +前缀缓存 | 878.8 | +4.6% | 1541 / 2816 ms | 10.61 ms | 199 | 64.0% | **6144** |
| L4 +chunked prefill（128） | 736.7 | **−16.2%** | 1994 / 3527 ms | 10.62 ms | 227 | 60.2% | 6144 |
| L5 +compile(decode)，再上图 | **969.7** | +10.3% | **1445 / 2585 ms** | **8.94 ms** | 199 | 58.6% | 6144 |

（一次运行内的六级对照；L2 比 L1 低 3.6% 是**噪声不是退步**——这台机跨运行能漂 10%，
L3 又回到 L1 之上。L5 的编译 + 捕获 11 秒，算在计时窗口外。）

六级的读法：

- **图拿走大头（1.84×）**，因为它消掉的是"每步 5000 次派发"；步数一步没变（205），
  变的只是每步成本。
- **continuous batching 只 ±4%**：它省的是波次尾巴的空槽，48 条 ÷ 16 槽只有 3 波，
  尾巴本来就短；它的价值在长尾负载（见 §4.7 的 2×2，那里是 +30%）。
- **前缀缓存 +4.6%**：48 条里有 32 条命中（6144 token），省的是 prefill；吞吐提升小
  是因为这份负载的 prefill 只占一小部分，它真正买到的是尾延迟（§4.3 的 p99 6.5×）。
- **chunked prefill 在这里是负收益（−16.2%）**：块切到 128 后，一步里塞进的 prompt
  只有 128 token，prefill 次数从 48 涨到 227 步；与本项目 §4.7 的结论一致——**prefill
  的固定开销 F≈32 ms 远大于一步 decode，切碎调用换不出吞吐**，只有当长 prompt 会把
  decode 卡住（尖峰）时才值得开。
- **L5 的 compile 只编 decode**：prefill 的序列长度每条都不同，整模型交给 inductor
  会按长度反复重编；decode 形状固定，编一次（11 秒）省每步约 10%——与 §0.2 的同进程
  逐步测量（9.4 → 8.5 ms）互相印证。另一次运行里 L5 的 tok/s 反而低于 L3，属跨运行漂移，
  不敢当成"再快 10%"的绝对结论。

一句话总结这一条主线：**profile 说"启动占 55%–64%"，于是上图；图上完剩的是算子
数量，于是融合；算子压完 GPU 仍有 35% 空闲，于是动调度——每一步都是上一步量出来的
结果，不是照着清单挨个做。**

### 0.5 已知限制：多请求并行时，引擎不逐位可复现

这一节是查验收判据时撞出来的，**和 CUDA Graph 无关**，但决定了"一致性"该怎么验。

现象（`_p3_bitexact.py`：8 条请求、prompt 64、输出 32、greedy、同一个进程）：

| 对照 | 8 条里完全一致的 | token 级吻合 |
|---|---|---|
| eager 第 1 遍 vs 第 2 遍 | 0/8 | 69/256 = 27.0% |
| eager 第 1 遍 vs 第 3 遍 | 0/8 | 18/256 = 7.0% |
| eager vs 单尺寸图（16 行） | 0/8 | 35/256 = 13.7% |
| eager vs 多尺寸图 | 0/8 | 46/256 = 18.0% |
| 单尺寸图 vs 多尺寸图 | 0/8 | 48/256 = 18.8% |

读法：**图与 eager 的差异落在 eager 自己两遍之间那条 7%–27% 的带子里**，所以不能
说"图改了结果"，但也**不能说"图与 eager 逐位一致"**——eager 自己就不一致。

根因收窄了四步（脚本 `_p7_kernel_det.py`、`_p11_layer_diff.py`、`_p13_pool_diff.py`）：

1. **冻结状态连跑同一前向**：默认配置下 4 次两两不同，真实行（0..7）的 logits 差
   2–6，填充行（8..15）恒 0.000e+00 ⇒ 不是"上一轮残留"，同一份输入就能给出不同结果；
2. 打开 `torch.use_deterministic_algorithms(True)` 并设 `CUBLAS_WORKSPACE_CONFIG=:4096:8`
   后，**4 次逐位相同** ⇒ 可复现性可以由外部开关买到，说明不是图的锅；
3. 裸 `torch.matmul` 与 `F.linear` 在四个真实形状（896→896、896→4864、4864→896、
   896→151936）上各连跑 60 次：**0/60 次不同**（`_p10_matmul_det.py`）⇒ 不是 cuBLAS
   单算子的确定性；
4. 逐层比：`L0.input_layernorm` 的输出两遍**逐位相同**、`L0.attn` 的输出差 6.3e-02
   ⇒ 分叉发生在"写新 token 的 K/V + Triton decode kernel 读池"这一步；把两遍的池
   做 diff，K 有 253 个格子、V 有 736 个格子被改写，集中在 slot=7。

已知的边界：**单条请求是稳的**（`_p5_rtdet.py`：单请求连跑 3 次 3/3 完全一致），
只有一波里同时跑 8 条才乱。所以

- 验收判据改成"同一路径多次运行的吻合率"和"质量类对照"，不再用 token 逐位一致；
- §1.3 里那几条"逐位一致"只在**单行 5 token** 的条件下成立，不能外推；
- 根因还没定位到最后一行（怀疑 decode 分支的 `pk[blk, off] = kk` 与块表复用），
  列在 §7 已知限制第 1 条。

### 0.6 把 GPU 榨干：969.7 → 6345.0 tok/s（`_p16`–`_p21`）

L5 之后 GPU 利用率掉到 58.6%，但那不是"没活干"，而是**每步喂给 GPU 的活太少**。
这一节问的是另一个问题：同一份负载，**吞吐的上限在哪**。

负载：48 条同时到达、prompt 256（前 192 token 相同）、输出 64、greedy，
`max_running` 放到 48（= 引擎 `max_rows`）。五次改动，前四次只在同一次运行内对比：
| 改动 | tok/s | 相对上一步 | 量出来的依据 |
|---|---|---|---|
| L5（max_running 16） | 969.7 | — | §0.4 |
| ① decode 行数 16 → 48 | 908.3 | 0.94× | `_p16_batch_sweep.py --sizes 48`：行数上去但一步变长，打平 |
| ② 批量 prefill（`engine.prefill_rows`） | **1631.9** | **1.80×** | `_p17`：4/8/16 行 prefill 85.64/170.31/346.25 ms → 批量 25.95/36.13/55.14 ms（**3.30× / 4.71× / 6.28×**） |
| ③ 写 KV 池改成一次高级索引 | 同上（含在②里） | — | `_p18`：16 行一次 122.6 ms 里，逐行 `pk[b,off]=k` 的 16 次 scatter 占 **34.3–35.5 ms**，换成 `pk[blocks, offs] = K` 只要 0.6 ms |
| ④ 每步一次 H2D（`_stage_many`） | **2488.3** | 1.52× | `_p15_step_split.py`：decode 调用内 **12.75 → 7.06 ms**，一步 21.87 → 16.07 ms |
| ⑤ 迟到的前缀命中（`_adopt_prefix`） | **4614.8** | 1.85× | `_p19_step_host.py`：prefill_rows **654.5 → 202.5 ms**，12 次 × 4 行 → 4 次 × 12 行 |

三个机制，各管一段：

- **②③ 是"把同一份权重读一遍办更多事"**：prefill 每行都要读一遍全部权重，4 行一批
  时权重读一次摊给 4 行 —— 这是它 3.3–6.3 倍的来源；而写 KV 的逐行 scatter 是纯
  overhead，16 次合 1 次后从 35 ms 降到 0.6 ms。
- **④ 是"把 240 次小拷贝合 4 次"**：48 行 decode 每行要拷块表、seq、token，原来
  48 × 5 = 240 次 pinned H2D（每次几十 µs）；改成在 CPU 拼好整张再 `copy_` 4 次。
- **⑤ 是"别重复算同一条前缀"**：`_claim_blocks` 只在准入那一刻查表，而 48 条同时
  到达时第 1 步只够 prefill 4 条 —— 其余 44 条早已准入、`num_computed` 还是 0，
  于是把 192 token 的共享前缀各算一遍（12 次 prefill 全是 4 行 × 256 token）。补一次
  查表后变成 4 次 × 12 行 × 64 token，prefill 段从 54.6% 降到 30.3%。

改完之后 `_p19` 的步内分解（同一份负载、一次运行）：

```
4599.3 tok/s  wall 0.668 s  step 中位 7.59 ms
decode        443.2 ms (66.4%)  64 次 × 6.93 ms  47.2 行/次
prefill_rows  202.5 ms (30.3%)   4 次 × 50.64 ms  12.0 行/次
主机段         21.7 ms ( 3.3%)  0.33 ms/步
```

`_p16` 复跑两次 48 行：**4599.3 / 4614.8 tok/s**（差 0.3%），ITL p50 7.64 ms，
一步 44.5 token，按 48 行图 4.58 ms 算的上界是 10480 tok/s —— 现在是它的 44%。

**再往上加同时跑的请求**（`_p19_step_host.py --requests N --max-running N
--num-blocks 4096`，同一份负载按比例放大）：

| 同时跑 | tok/s | 一步 | decode 一次 | 行/次 | prefill |
|---|---|---|---|---|---|
| 48 | 4599.3 | 7.59 ms | 6.93 ms | 47.2 | 202.5 ms（4 次） |
| **96** | **6345.0** | 10.44 ms | 9.83 ms | 94.5 | 295.9 ms（7 次） |
| 144 | 5922.5 | 18.32 ms | 17.53 ms | 141.8 | 373.1 ms（10 次） |

96 行是实测最优点：**6345.0 tok/s = L5 的 6.54 倍**。144 行掉到 5922.5，而且那一次
decode 每步 17.53 ms 对 96 行的 9.83 ms —— 行数涨 1.5 倍、时间涨 1.78 倍，摊到每行
反而更贵（这次还撞上 `torch._dynamo hit config.recompile_limit (8)`，141 行的形状
没进图，只能跑 eager，所以只当参考，不当作"144 行更慢"的结论）。

这两个数字也说明了**为什么这里不是"算力用满了"**：96 行一步 9.83 ms，
算 2×0.494e9×96 = 94.8 GFLOP → 9.6 TFLOP/s（峰值 26），搬 942 MB 权重 →
96 GB/s（实测拷贝上限 300+）。两头都只到三分之一，说明这一步是**延迟受限**：
图里那几百个小 kernel 每个只跑几微秒，谁都没把 SM 和 HBM 喂满。再往上要么让
每步更长（chunked prefill 那种思路，但 §0.4 已证它在这份负载上是负收益），
要么把 decode 的小 kernel 再融一层（inductor 已做 elementwise 融合，剩下的
`addmm` 已经是 cuBLAS 了）。

#### 极限测试：全开之后最高 9.8k tok/s（`_p22_limit.py`）

上面是"一步步证明每一步值多少"。极限测试反过来：**把五条优化全开着**，只改同时
跑多少条，看这一版最快能到哪。负载：prompt 256（共享 192）+ 输出 128、全部同时
到达、`num_blocks=8192`、compile(decode) + 多尺寸图 + 批量 prefill + 一次 H2D +
迟到的前缀命中，每换一个并发都新建 `ServingRuntime`（块分配器与前缀缓存都是冷的）。

同一进程内扫（避免跨进程时钟漂移）：

| 同时跑 | tok/s | 一步 | tok/步 | util | TTFT p50 |
|---|---|---|---|---|---|
| 64 | 5692.2 | 8.67 ms | 63.5 | 71.7% | 380.9 ms |
| 96 | 7024.5 | 10.90 ms | 95.3 | 79.1% | 365.9 ms |
| 128 | 8286.9–9331.8 | 10.71–11.07 ms | 127.0 | 73–80% | 378.2–558.8 ms |
| 160 | 8951.1 | 14.55 ms | 158.8 | 79.5% | 424.4 ms |
| 192 | 9025.2–9745.8 | 15.60–16.48 ms | 190.5 | 72–77% | 476.5–599.7 ms |
| 224 | 9061.0 | 20.62 ms | 222.3 | 76.3% | 546.5 ms |
| **256** | **9640.9–9820.4** | 21.64–21.90 ms | 254.0 | 75–76% | 586.4–636.4 ms |

**最高 9820.4 tok/s @ 256 并发**（另一次 9640.9，同配置两次差 1.9%）。192 与 256
的 190–254 tok/步说明每一步几乎是满载在跑；util 停在 76% 是因为最后几步只剩
个位数请求（与 §0.6 开头同一个原因）。

两条这次才发现的坑：

- **图的粒度决定高并发下有没有白算**。只捕获 1/2/4/…/128/256 时，192 行会被
  `_graph_for` 路由到 256 行的图 → 白算 64 行，实测 192 行只有 **7911.3** tok/s，
  比 128 行（9331.8）还低。把粒度改成"64 之后每 16 行一张"后，192 行回到
  **9025.2 / 9745.8**（`limit_sweep.json` 与 `limit_repeat.json` 的对照）。
- **dynamo 默认 `recompile_limit=8`**：decode 编一次只管一种行数，8 种形状就撞上限，
  后面的形状悄悄退回 eager —— 测出来的就不是"最好那版"。`_p22` 把它抬到 64。

按 256 行一步 21.7 ms 算：2×0.494e9×256 = 253 GFLOP → **11.7 TFLOP/s**，搬 942 MB
→ **43 GB/s**。比 96 行时的 9.6 TFLOP/s / 96 GB/s 更偏离两台机器上限，说明并发加到
这里**已经不再是"喂不饱"的问题，而是每步那几百个小 kernel 的固定延迟**：行数翻倍，
时间基本翻倍，摊到每行的成本不变。要到"算力受限"得让每步的 token 数再涨一个量级
（或把 decode 的小 kernel 再融一层），这两条都已超出"调度"的范围。

诚实的边界：

- **util 58% 不代表 GPU 闲**：最后几步只剩个位数请求在跑，这几步的 util 接近 0，
  但它们只占几十毫秒；同一份负载的 util 在 79.2%（④之后）与 58.0%（⑤之后）之间跳，
  是因为总墙钟从 0.97 s 缩到 0.67 s，尾巴的权重变大了。**要看吞吐，不看 util**。
- **64 行反而只有 3978.5 tok/s**：那次运行所有图的时间整体高 50%（6.4–8.0 ms 对
  4.2–4.9 ms），是降频，不是行数更多的代价。（那次 `_p16` 的请求数固定 48，
  所以 64/96/128 只是"多算填充行"，不能当并发结论 —— 上面那张表才是真并发。）
- **prefill 还没到顶**：4 次 50.64 ms 喂 768 token = 15.2k tok/s，而 decode 侧 48 行
  已经能到 10.5k tok/s 的图时间；prefill 的形状是 12 行 × 64 token，还没试过
  compile/图（序列长度每种都不同，会反复重编）。
- `_p21_stage_cost.py` 把 decode 的 6.86 ms 再拆一层：staging（48 行块表 + seq +
  token）**0.573 ms**、`tokbuf.tolist()`（48 个 int64）**0.029 ms**，其余都是图。
  也就是说主机侧已经没有可捡的了，剩下全在 GPU 上。
- 前缀命中路径的等价性单测：`_p20_prefix_equiv.py` 同一 prompt 连生成 3 次
  （第 2 次起走 `_adopt_prefix`），token 32/32/32 全一致，`n_prefix_hit_tokens=510`。

#### 再加并发也到不了算力受限：瓶颈是"小矩阵 + 单 token 的注意力"（`_p23`–`_p26`）

上面那张表停在 256。再往上加同时跑的请求，**吞吐不涨反跌**，而且这次能说清为什么。

三个新工具（都在 `p6/`，数字全部同进程）：

- `_p23_scale.py`：一个进程内扫多档行数；同时数 `prefill_rows/prefill_tokens/decode_rows`
  算 FLOP 总账（`n_body = 24×(4h²+3h·ff) = 391M`、`n_head = vocab×h = 136M`）；
  并用一次 2048³ matmul 标定"此刻算力"，把 tok/s 归一化到同一基准。
- `_p25_shape.py`：**形状上限**。按本模型真实尺寸测 cuBLAS 在给定 M 下的 TFLOP/s。
- `_p26_step_breakdown.py`：把一步 decode 拆成 staging / replay / 分页注意力 / 其余。

| 同时跑 | tok/s（归一后） | 一步 | 每行每步 | 整段 TFLOP/s | 占 33.7 峰值 |
|---|---|---|---|---|---|
| 192 | 9025.2–9745.8 | 15.60–16.48 ms | 82 µs | — | — |
| **256** | **9257.3** | **21.63 ms** | **85 µs** | **10.64** | **31.6%** |
| 384 | 7675.5 | 36.27 ms | 95 µs | 8.57 | 25.4% |
| 512 | 8488.7 | 52.05 ms | 102 µs | 9.34 | 27.7% |

**每行每步的成本随行数上升（85 → 95 → 102 µs）**，所以加并发只是把同一份效率放大，
不会把利用率推上去。为什么摊不薄：

- 唯一的"固定成本"是权重读取（942 MB）。256 行时它只对应 **43 GB/s**（拷贝上限 300+），
  也就是说权重早就不贵了；再加行，GEMM 计算与每行自己的 KV 读写都线性上涨，
  没有可以摊的东西。
- **分页注意力一步占 24%**（`_p26`：图 30.99 ms 里注意力 7.52 ms；按比例折到 21.63 ms
  的一步约 5.2 ms）。它的字节数是"行 × 上下文"，每层 256×384×2 kv 头×64 维×2(K,V)×2 B
  ≈ 50 MB，0.313 ms 读完 → **约 160 GB/s**。这个 kernel 每读一个字节只做约 1 次乘加，
  天生字节受限；要减只能减字节（fp8 KV）或让一次读服务多个 token（多 token 解码）。
- **GEMM 侧也没到顶**：按形状上限（M=256 时 MLP 32.2 / Attn 方阵 17.3 / Head 28.3，
  折算 **27.7 TFLOP/s**）算，一步的理想是 9.7 ms；实测一步 21.63 ms 减掉注意力
  约 5.2 ms 后是 16.4 ms 干 269.5 GFLOP → **16.4 TFLOP/s，是形状上限的 59%**。

所以"算力受限"和"带宽受限"两边都还没到：算力 12.4 TF/s（decode 步，含 LM head）
对 27.7 是 45%，注意力带宽 160 GB/s 对 300 是 53%，权重 43 GB/s 是 14%。卡住的是
**形状**——decode 每行只出 1 个 token，矩阵的 M 就是行数，M=256 的 cuBLAS 效率只有
M=2048 的 82%，而分页注意力在这种"每字节 1 次乘加"的比例下注定是访存题。

两条真能再上一个台阶的路，都不在调度里：

- **多 token 解码**（一次前向喂 2–4 个 token/行）：KV 只读一遍却服务多个 token，
  注意力字节按 token 数摊薄，是这套结构里唯一能把带宽题变成算力题的办法。
- **KV 用 fp8 存**：注意力字节直接减半，代价是 §4.4 已经量过的精度与反量化开销。

两条都要重做正确性与精度验证，属于"改模型/数值格式"，不是这一节的调度范围。

诚实边界：

- 这台卡的时钟在 100% util、114 W、60–66 °C 下仍会在 **1560 → 457 → 990 → 682 MHz**
  之间跳（`_p24_clocks.py` 实测，`clocks.max.sm` 报 3090）。同一份代码两次跑出
  2612.7 与 9465.9 tok/s 的差别就是这么来的，所以上表全部用同进程标定归一化 + 取中位；
  `scale_wide2.json` 那轮（2612.7/2492.8/2274.0）是降频期，不作为结论。
- "峰值 33.7 TFLOP/s" 是 2048³ 大矩阵的数；本模型 decode 的形状连 2048 行也只有
  26.9，所以拿 33.7 当分母会把一切算得偏低。判断"还差多少"要用 `_p25` 的形状上限。
- 384 行比 512 行还慢（7675.5 对 8488.7）是一次运行内的中位数，两者都在降频带附近；
  能确定的只是**都不如 256**，具体谁更差不必当结论。

#### 融不掉的那 52%：先证伪"点算子是大头"，再压 staging（`_p31`–`_p37`）

上面说"要把小 kernel 再融一层"。真去做之前先做**消融**，结论和直觉相反。

`_p32_ablate.py`（同一个进程、256 行，每次都在**编译之前**换掉算子再重建图）：

| 模式 | 一步 | 相对 full |
|---|---|---|
| `full` | 24.856 ms（10299 tok/s） | — |
| `no_rope` | 25.600 ms | **-3.0%（反而慢）** |
| `no_norm` | 24.358 ms | 省 2.0% |
| `no_silu` | 198.127 ms | 无效（`Identity` 让 inductor 换了布局，不能算） |

`_p31_kernels.py`（`TORCH_LOGS=output_code`）把 inductor 生成的 kernel 数了一遍，
原来点算子**早就被融合干净了**：

- RoPE 每层 3 个融合 kernel，其中一个名字里带 `index_put` —— K 的旋转与写池已经同核；
- `triton_poi_fused__unsafe_view_mul_silu_5`：SiLU×gate 已融合；
- `triton_per_fused__..._add_mean_mul_pow_rsqrt_{8,9,10,11}`：RMSNorm+残差加，persistent reduction；
- 剩下的 `extern_kernels` 只有每层 7 个 cuBLAS GEMM（q/k/v/o + gate/up/down，其中 k、v 的 N 只有 128）。

所以"再融一层点算子"最多值 2%。真正的大头得靠 `_p33_compose.py` 在同一时钟下拆：

| 块 | 改写前 | 改写后 | 说明 |
|---|---|---|---|
| 全量一步 | 25.701 ms | 17.270 ms | 两次运行时钟不同，绝对值不可比 |
| staging | **3.634 ms（14.1%）** | **0.600 ms（3.5%）** | 纯主机时间，可比 |
| replay | 21.782 ms | 16.986 ms | 含图启动 |
| 其中 分页注意力 | 8.303 ms（32.3%） | 5.316 ms（30.8%） | 每层 0.35 → 0.22 ms |
| 其中 lm_head | 3.164 ms（12.3%） | 2.557 ms（14.8%） | 单个 256×896×152k 的 GEMM |
| 其余（24 层 GEMM+点算子+图） | 10.315 ms（40.1%） | 9.113 ms（52.8%） | 每层 0.43 → 0.38 ms |

两处真改动：

1. **staging 改写（`_p36`/`_p37` 配对）**。`_stage_many` 原来对每一行做 5 次 ATen 派发
   （`fill_` + 索引赋值 + 3 个标量写），256 行就是 1280 次。改成直接写 page-locked 内存的
   **numpy 视图**，并把"每行块数相同"的常见情形整片 reshape 写回：
   `2.694 → 0.234 ms（11.5×）`；放回一步里 `19.78 → 18.50 ms（**1.130×**，每轮 1.046–1.204）`，
   吞吐 `12940 → 13840 tok/s`。两种实现写出的主机暂存**逐位相同**（`_p36` 里有断言）。
2. **GQA 共享 attention（`_p35` 配对）**。旧 kernel 的 grid 是 `rows × hq`，同一行的 7 个
   query 头把同一份 K/V 各读一遍。改成 `grid = rows × hkv`、一个 program 算 7 个 query 头
   （两个 `tl.dot`，`GP=16`）：`21.814 → 20.703 ms`，**1.054×**。只有 5.4% 是因为那 7 倍
   重复读**大部分被 L2 吃掉了** —— 实测每层 50 MB / 0.35 ms ≈ 143 GB/s，只有拷贝上限的
   48%，卡的是延迟与利用率，不是 DRAM 字节。
   正确性：`_selftest_kernel.py --model` 十节全过，含"真模型 token 与 HF 逐位一致"、
   "图与 eager 逐位一致"；导出开关 `PAGED_DECODE_GQA=0` 可退回旧 kernel。

3. **q/k/v 三个 GEMM 合成一个（`_p38` 配对）：1.010×，等于没赚**。k、v 的 N 只有 128，
   本以为这两次调用几乎白占一个 kernel（`_p25`：N=128 的效率约是 N=2048 的 18%），
   实测每轮比值 1.014/1.007/1.058/0.984，中位 1.010 —— 那两次瘦 GEMM 总共才
   0.042 ms/层，省下来落在噪声里。代码留着（`PagedEngine(fuse_qkv=True)`，
   默认关），因为它是 token 逐位一致的（`QKV_FUSED=1 _selftest_kernel.py` 十节全过）。

**改完之后的并发曲线**（`_p23_scale.py --rows-list 128,192,256`，一个进程、每档两轮、
按此刻算力归一化）：

| 同时跑 | tok/s（归一后） | 一步 | 每行每步 | 整段 TFLOP/s | 占 33.7 峰值 |
|---|---|---|---|---|---|
| 128 | 8695.1（9850.2） | 9.97–10.02 ms | 78 µs | 10.84–12.20 | 32–36% |
| **192** | **11961.3（12373.2）** | **11.71 ms** | **61 µs** | **14.13** | **41.9%** |
| 256 | 12001.9（12106.0） | 16.14 ms | 63 µs | 13.79 | 40.9% |

对照这一节之前（`bebe42a`/`c5d8eea` 那两轮）：192 行是 9025.2–9745.8、256 行是
9640.9–9820.4。**同一档并发 192 行从 9.7k 涨到 12.4k（+27%）**，最优点也从 256 挪到 192。

诚实边界：这是两次运行、各自归一化后的对照（跨运行），不是同进程配对；能确定的是
staging 的 1.130×（`_p37`）与 GQA 的 1.054×（`_p35`）这两个**同进程**比值，两者乘起来
是 1.19×，与 192 行上的 1.27× 差在时钟与噪声上。**每行每步 61 µs** 说明加并发仍然
不摊薄（拿它和 §0.6 的 85 µs 比，改善来自 kernel 与主机侧，不是来自行数）。

剩下的空间在哪：注意力每读 1 字节只做约 1 次乘加，要减只能减字节（fp8/int8 KV）或让一次
读服务多个 token（多 token 解码）；GEMM 的 7 个 cuBLAS 已经贴住形状上限（每层 0.38 ms，
`_p25` 的 M=256 上限）。两条都要改数值格式或改解码结构，都要重做正确性验证。

```bash
$PY _p32_ablate.py --model "$M" --rows 256 --modes full,no_rope,no_norm   # 消融
$PY _p33_compose.py --model "$M" --rows 256                                # 一步的构成
$PY _p36_stage_ab.py --model "$M" --rows 256 --rounds 5                     # staging A/B
$PY _p37_step_ab.py  --model "$M" --rows 256 --rounds 5                     # 一步 A/B
$PY _p35_gqa_ab.py   --model "$M" --rows 256 --rounds 4                     # GQA A/B
$PY _p39_kv_bytes.py                                                        # int8/fp16 的字节账单
```

### 0.9 为什么不把 KV 压成 int8（`_p39_kv_bytes.py`）

容易被混淆的一件事：**显存容量**和**每步搬的字节**是两个瓶颈。这台机器上容量确实富余
（权重 1.7 GB / 8 GB，256 行 KV 池才 50 MB），但没人说 int8 是为了省容量 —— 它是为了把
注意力每步要读的字节砍一半。所以判据不是"占了多少显存"，而是"搬这些字节花多久、
现在离带宽上限还有多远"。

同一个 shape（192 行、14 个 query 头 / 2 个 kv 头、head_dim 64、块 16），只换池子精度和
kernel，各 20 次取中位（`_p39_kv_bytes.py`）：

| 上下文 | fp16 旧 kernel | fp16 + GQA 共享 | int8（per-channel） | int8 / GQA |
|---|---|---|---|---|
| 128 | 78.5 µs（160.2 GB/s） | **40.1 µs（313.9 GB/s）** | 113.8 µs（55.3 GB/s） | 0.35× |
| 256 | 124.4 µs（202.3 GB/s） | **82.5 µs（305.0 GB/s）** | 170.0 µs（74.0 GB/s） | 0.49× |
| 384 | 193.8 µs（194.8 GB/s） | **157.7 µs（239.4 GB/s）** | 227.0 µs（83.2 GB/s） | 0.69× |
| 512 | 243.2 µs（207.0 GB/s） | **190.4 µs（264.3 GB/s）** | 288.3 µs（87.3 GB/s） | 0.66× |

三件事：

1. **GQA 那条已经贴住带宽上限**（`_p15` 实测 D2D 拷贝 296.5–314.2 GB/s，这里 264–314）。
   也就是说注意力"利用率不高"这个判断对它不成立 —— 它是这台机器上**唯一真正带宽受限**的
   kernel，再快只能少读字节。
2. **现成的 int8 kernel 反而慢**：0.69–0.85× 于 fp16 旧版、0.35–0.69× 于 GQA 版。原因是它
   还是"每行每头一个 program"的旧布局（7 倍冗余读）再加一次反量化乘加，有效带宽只有
   55–87 GB/s —— 是**指令与延迟受限**，不是字节受限。这与 §7 里"int8 单行 0.896×"是同一个
   现象，那次只知道慢，这次知道慢在哪。
3. 想让 int8 真的赢，得先写一个 GQA 共享的 q8 kernel，并证明它能跑回 300 GB/s；即使做成，
   收益上限也是把注意力那一段（一步的 30.8%）减半，即整步最多 15%。

所以**这一轮不做 int8 KV**：容量不是瓶颈，而"字节"这条路上 fp16 已经到顶、int8 的现成
实现离顶还有 4 倍。同样动机下更划算的是让**一次 KV 读服务多个 token**（多 token 解码），
它把字节摊到 token 上，而不是换个更小的格式。

### 0.10 把 batch 容量加到底：192 行是拐点（`_p40`/`_p41`）

先看原来的配置账 —— 这块之前**根本没放开**：

| 参数 | 原默认 | ctx=384 时能装 |
|---|---|---|
| `RuntimeConfig.max_running` | 16 | 16 条请求（一步最多 16 行） |
| `PagedEngine.max_rows` | 64 | 一步最多 64 行，多出来的排下一轮 |
| `RuntimeConfig.num_blocks` | 2048 | 2048 块 ÷ 24 块/条 = **85 条**（ctx 384） |

也就是说默认配置下这张卡只用到 16 行。把它加到 192/8192（`runtime.py`、`run_server.sh`
已改）是纯配置改动，吞吐从 §0.6 的 970 涨到 12.4k tok/s。**但"越大越好"只到 192 为止。**

判据用 `_p40_step_scale.py`：一个进程、一套引擎、每档一张图（`capture()` 只认第一次
调用，分多次传尺寸无效，没捕到的会退回 max_rows 的 eager 路径，一步能慢 5 倍 ——
这个坑我先踩了一次），7 档交替 3 轮取中位，每轮开头用 2048³ matmul 探一次当前算力
（30.6–31.5 TFLOP/s，说明没有降频污染）：

| 行数 | 一步 | tok/s | 每行 µs | 整段 TFLOP/s |
|---|---|---|---|---|
| 128 | 14.980 ms | 8544.7 | 117.0 | 9.01 |
| **192** | **20.489 ms** | **9370.7** | **106.7** | **9.88** |
| 256 | 29.330 ms | 8728.3 | 114.6 | 9.20 |
| 320 | 38.473 ms | 8317.4 | 120.2 | 8.77 |
| 384 | 50.186 ms | 7651.5 | 130.7 | 8.06 |
| 448 | 62.687 ms | 7146.6 | 139.9 | 7.53 |
| 512 | 75.323 ms | 6797.4 | 147.1 | 7.16 |

每行成本先降后升：192 行最便宜（106.7 µs），到 512 行贵 38%。换上下文长度能不能解释？
不能 —— 三个 ctx 的曲线形状一样（每行 µs）：

| 行数 | ctx 128 | ctx 384 | ctx 768 |
|---|---|---|---|
| 128 | 95.3 | 117.0 | 182.8 |
| 192 | **94.1** | **106.7** | 187.8 |
| 256 | 101.0 | 114.6 | 197.3 |
| 384 | 117.7 | 130.7 | 234.3 |
| 512 | 136.8 | 147.1 | 270.6 |

如果原因是"KV 工作集超过 32 MiB 的 L2"，ctx 128 时 512 行的池子只有 33.5 MB、该是平的；
它照样涨 45%，所以涨的不是 KV 块能不能缓存住，而是**行数本身**。

`_p41_step_parts.py` 把一步拆开，确认涨的是 GPU 侧（主机侧几乎不变）：

| 行数 | staging | replay+sync | replay 不等 | tolist | 合计 |
|---|---|---|---|---|---|
| 128 | 0.361 ms | 16.261 ms | 15.040 ms | 0.033 ms | 16.655 ms |
| 256 | 0.389 ms | 32.551 ms | 32.887 ms | 0.030 ms | 32.970 ms |
| 512 | 0.535 ms | 74.589 ms | 75.799 ms | 0.041 ms | 75.166 ms |

显存那头离瓶颈很远：512 行时整卡 **1.9 GB / 8 GB**，KV 池只有 33.5 MB（ctx 128）到
100 MB（ctx 384）。按线性外推，要把 8 GB 吃满得五千条并发，而那时每行成本只会更高。

服务实测也一致（`_p23_scale.py --rows-list 512`，同一份负载，192 行那组是 11961.3）：

| 同时跑 | tok/s | 一步 | TTFT p50 | 整段 TFLOP/s | util |
|---|---|---|---|---|---|
| 192（默认改成的值） | **11961.3** | 11.71 ms | — | 14.13 | 99%+ |
| 512 | 9142.1 | 42.09 ms | **1746 ms** | 10.06（29.9%） | 79.7% |

**同样一份负载，把容量从 192 加到 512，吞吐掉 24%、首 token 延迟涨到 1.7 s。**

结论：**容量不是杠杆，拐点在 192。** 默认值改成 `max_running=192 / num_blocks=8192`
（ctx≤512 的 192 条请求刚好装得下），再往上加只会让尾延迟和每行成本一起涨。
这一步之后真正剩下的杠杆是"每行要干的活"：多 token 解码（一次 KV 读服务多个 token）
或换更小的数值格式 —— 两条都要重验 token 一致性。

诚实边界：这张表的绝对值比服务实测低（128 行 15.0 ms 对服务 10.0 ms），因为 `_p40` 量的是
"恰好 H 行、每步都满"的稳态，服务里一步的行数一直在变（请求陆续退出、prefill 穿插）。
**它用来比形状，不用来当 tok/s 的最终数字**；最终数字仍以 §0.8 的服务实测为准。

```bash
$PY _p40_step_scale.py --model "$M" --heights 128,192,256,320,384,448,512 --rounds 3
$PY _p41_step_parts.py  --model "$M" --heights 128,192,256,320,384,448,512 --rounds 3
```

## 1. 这份代码验到什么程度

**下面每一行的"结果"都是我在这台机器上真跑出来的数字，命令在第 8 节可以逐条复现。**
没有跑过的部分会在行内直接标"未验"，不混在"通过"里。

### 1.1 不需要 GPU 的部分（任何机器可复现）

| 模块 | 怎么验的 | 结果 |
| --- | --- | --- |
| `blocks.py` 块分配器（refcount / free list / CoW / 链式哈希前缀缓存） | `_selftest.py` | 10/10 例通过，含"块被二次发出导致缓存失效"这条脏数据 bug |
| `scheduler.py` 调度器（continuous/wave 准入 / chunked prefill / 抢占 / beam fork） | `_selftest.py` | 14 步收敛、每步 ≤64 token、抢占 3 次后输出与不抢占**逐 token 一致**、wave 一波塞满 |
| `runtime.py` 生命周期（提交/超时/取消/记账/驱动线程） | `_selftest_runtime.py` | 12/12 例：SSE 逐字节分帧、EOS 摘除、取消、超时、引擎抛异常不卡死 |
| `stats.py` / `workload.py` / `protocol.py` / `kvquant.py` | `_selftest.py` + `_selftest_runtime.py` | 分位数、Poisson 到达、SSE 帧格式、KV 显存账全部有断言 |
| HTTP 层（流式 / 非流式 / 指标 / 优雅退出 / 参数校验） | `_w24_fake_server.sh`（桩引擎，无 GPU） | 15 项断言全过（见 1.2） |
| **容器本身**（构建 / 非 root / HEALTHCHECK / 端口映射 / SSE / 指标 / SIGTERM） | `_w26_docker_fake.sh`（`Dockerfile.fake`，不含 torch） | **17 项断言全过**，镜像 54.2 MB |
| 交付前静态接线检查 | `_w23_check.py` | 17 项：语法 + "关键分支存在"（防止代码写了但进不去） |

### 1.2 HTTP 层逐项（`bash _w24_fake_server.sh`，桩引擎每步 3 ms）

```
✅ /healthz 报 ok                        ✅ 带 timings.ttft_ms / itl_ms / queue_ms
✅ /healthz 里能看出跑的是哪个引擎        ✅ 流式帧是 chat.completion.chunk
✅ 返回 assistant 消息                   ✅ 以 data: [DONE] 收尾（实测 4 帧）
✅ /v1/stream 吐 token_ids               ✅ /metrics 有 ttft/itl 分位（单位秒）
✅ 有前缀命中计数器                      ✅ 有 KV 占用率
✅ 空 prompt 返回 400                    ✅ SIGTERM 后 6 秒内退出
```

### 1.3 需要 GPU 的部分（三个自检脚本，`bash _w14_regress.sh` 一次跑完）

`_selftest_kernel.py` 十节全过（23 项 OK，裸机与容器各一遍），关键值：

| 检查 | 结果 |
| --- | --- |
| 块表可置换 / 行独立 / 写入位置正确 | 通过（`max|diff| = 0`） |
| 分页 decode kernel vs `gather_sdpa` | `rel = 8.626e-04` |
| vs 朴素 Python 循环（第二参照实现） | `rel = 9.057e-04` |
| q 为 3 维时的便利写法 | 与 2 维结果一致 |
| **prefill 不偷看未来**（定义级不变量：`v[t]=t` 时输出必 ≤ t） | 越界 0 项 |
| int8：量化往返 K / V | `6.341e-03` / `6.452e-03`，截断率 0 |
| int8 kernel vs fp16 kernel | `rel = 8.711e-03` |
| 标量 scale 被 `TypeError` 拦下 | 通过（防止悄悄退回粗粒度） |
| CUDA Graph：捕获期 kernel 未执行 / 重置后归零 / 只读区不被写 | 通过 |
| 图 vs eager 输出 | **逐位一致** |
| 真模型 5 token vs HF 原路径 | **逐位一致** `[49434, 239, 101909, 15469, 110498]` |
| int8 池在**标定之后**立刻捕获 CUDA Graph，图 vs eager | **逐位一致** `[49434, 239, 101909, 15469]` |

最后一行是补出来的：这条组合路径此前根本没被跑过，一跑就崩
（`ValueError: seq 的元素数 1 少于行数 16`——标定内部会跑一次 prefill，把
`_active_rows` 改成 1，接着 `capture()` 却按 `max_rows` 行捕获）。修法是把
"decode 一步的形状契约"钉在 `_decode_once()` 里，并在捕获前断言
`_active_rows == max_rows`：图只会算部分行、且 replay **不报错**，只错数值。

| **真 GPU 镜像**（`Dockerfile`，torch 2.11.0+cu128 + Triton + 真模型） | `_w30_docker_gpu.sh` | 构建 1096 秒、**11.6 GB**；容器内版本三项 + **10 节 GPU 自检 23 项全过**（带 `--model`、挂 HF 缓存只读、判退出码） |
| **容器里的真引擎**（Qwen2.5-0.5B + 分页 KV + CUDA Graph → HTTP） | `_w31_gpu_serve.sh` | **9 秒就绪**；非流式/流式/指标/优雅退出全过（见 1.4） |

**没验过的一件事**：宿主机的 `nvidia-container-toolkit` 没装（`docker run --gpus all`
会报 `failed to discover GPU vendor from CDI`）。但 WSL2 的 CUDA 走 `/dev/dxg`，把
`/dev/dxg` 与 `/usr/lib/wsl/lib` 挂进容器就够 —— 上面那行"容器里的真引擎"就是这么跑通的，
`torch.cuda.is_available() → True`、`device_count → 1`。

### 1.4 容器内真引擎的一次完整请求（`bash _w31_gpu_serve.sh`）

```
== 2. 等引擎就绪 ==   第 9 秒：{"ok":true,"engine":"PagedEngine","step":1589}
== 3. 非流式 ==       KV cache，全称为键值对缓存，是一种在计算机系统中用于存储键值对数据的缓存…
                      timings {'ttft_ms': 423.12, 'e2e_ms': 693.34, 'itl_ms': 12.51, 'queue_ms': 0.51}
                      usage {'prompt_tokens': 35, 'completion_tokens': 24}
== 4. 流式 ==         FRAMES: 30 / 32 token  FIRST_MS: 251.4  GAPS: 10 10 10 10 16 10 ms
== 5. /metrics ==     serving_ttft_p50_seconds 0.3300 · serving_itl_p50_seconds 0.0122 ·
                      serving_steps_total 3052 · serving_prefix_hit_tokens_total 16
== 6. 日志 ==         serving 起来：24 层 · 14 q / 2 kv 头 · head_dim 64 · 2048 块 × 16 token（池 384.2 MiB）
== 7. 清理 ==         docker stop 退出码 0
```

流式那一行的 `GAPS` 是这次专门加的：**只有帧数够多、间隔在 ITL 量级，才说明 token 是一个一个
送到客户端的**。第一版这里只有 1 帧 —— 服务端插桩查到根因是 `rt.wait_tokens()` 会在事件循环里
阻塞（`Condition.wait`），把 uvicorn 写 socket 的回调一起饿住；丢进 `asyncio.to_thread` 也不行，
引擎线程在做 Python 级派发、GIL 被它攥着。改成**非阻塞 `h.take_new()` + `asyncio.sleep(POLL_S)`
（真 sleep，不是 `sleep(0)`）**才是 30 帧。这条不写进踩坑清单的话，下次还会有人用 `wait_tokens`。


---

## 2. 起服务

### 2.1 裸机（推荐，本机已验）

```bash
M=~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae55*
~/.venvs/torch/bin/python server.py --model $M --port 8000 --graph

curl -s localhost:8000/healthz
curl -sN localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model":"qwen","stream":true,
  "messages":[{"role":"user","content":"用一句话解释 KV cache"}],
  "max_tokens":32}'
```

`/v1/chat/completions` 是 OpenAI 兼容面（流式 SSE / 非流式）；`/v1/stream` 是**压测专用**接口，
收发裸 token id、绕开 tokenizer；`/metrics` 是手写的 Prometheus 文本。

### 2.2 容器

```bash
# A. 无 GPU 的镜像（只验 HTTP/SSE/指标/优雅退出，不装 torch，54 MB）
#    已验：一条命令把构建 + 起容器 + 17 项断言跑完
bash _w26_docker_fake.sh

# 手工做同样的事：
docker build -f Dockerfile.fake -t p6-serving:fake \
  --build-arg PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ .   # 国内加这句，否则 65 KB/s
docker run --rm -p 8000:8000 p6-serving:fake

# B. 真 GPU 的镜像（torch cu128 + Triton + 真模型，11.6 GB）
#    已验：本机构建 1096 秒，容器内 10 节 GPU 自检 + 真引擎 HTTP 全链路全过
bash _w30_docker_gpu.sh          # 构建 + 容器内版本/自检/桩引擎；国内自动走阿里云
bash _w31_gpu_serve.sh           # 在容器里起 Qwen2.5-0.5B + CUDA Graph，验到 SSE 逐 token
```

**宿主没装 nvidia-container-toolkit 也能用 GPU。** WSL2 的 CUDA 是走 `/dev/dxg` 的，
把两样东西挂进容器即可（本机实测 `cuInit→0`、`cuDeviceGetCount→1`、
`torch.cuda.is_available()→True`）：

```bash
docker run -d --name p6-gpu \
  --device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl -e LD_LIBRARY_PATH=/usr/lib/wsl/lib \
  -v ~/.cache/huggingface:/home/app/.cache/huggingface:ro \
  -e HF_HOME=/home/app/.cache/huggingface -p 8000:8000 \
  p6-serving:gpu --model Qwen/Qwen2.5-0.5B-Instruct --graph \
                 --num-blocks 2048 --max-running 16
```

### 2.3 三个踩过的坑（都在 Dockerfile 的注释里）

1. **`torch==2.11.0` 会装成 cu130**。PyPI 上的 `2.11.0` 就是 CUDA 13 编译的，
   而 `==2.11.0` 同时匹配 `2.11.0` 与 `2.11.0+cu130`（PEP 440 忽略本地版本号），
   解析器选更高的那个 → 容器里 `torch.cuda.is_available()` 报
   `The NVIDIA driver on your system is too old (found version 12080)`（宿主是 573.22 / CUDA 12.8）。
   必须写 `torch==2.11.0+cu128`，并配 `--find-links`（+cu128 只在 PyTorch 自己的索引里）
   + `--index-strategy unsafe-best-match`（否则 uv 只从第一个索引取包，`nvidia-*` 又只在 PyPI 镜像上）。
2. **gcc 是运行时依赖**，不是构建依赖。Triton 第一次用到 GPU 时要用 C 编译器编一段胶水
   （`triton/backends/nvidia/driver.py` 的 `CudaUtils`），slim 镜像里没有 → 
   `RuntimeError: Failed to find C compiler`。`cuda_available True` 但一跑 kernel 就崩。
3. **改代码后重建会重下 11 GB 依赖**：`COPY` 的缓存键包含文件模式，`/mnt/c` 上的文件是
   755、构建上下文在 ext4 上要 `chmod 644`。模式一变，`COPY requirements-serving.txt`
   这层就变，后面整层重装（实测白等 13 分钟）。`_w30_docker_gpu.sh` 里那句
   `find "$CTX" -maxdepth 1 -type f -exec chmod 644 {} +` 就是为这个。

两个镜像都**不装 curl**（`HEALTHCHECK` 用容器自带的 python 发请求）：本机实测 apt 装
`curl + ca-certificates` 要 **281 秒**，比装全部 Python 依赖还久。
PIP 源用 `ARG` 而不是 `ENV` —— 否则镜像会把"某个地区镜像"永远记在身上。


---

## 3. 架构：一条请求的完整路径

```
HTTP POST /v1/chat/completions
   │  server.py：JSON → prompt ids（走 chat template，没有就退化拼接）
   ▼
ServingRuntime.submit() ──► Scheduler.submit()      排队（fcfs / short_first）
   │                          ├─ 准入：块够就 alloc，不够就拒绝（不抢正在跑的）
   │                          └─ 前缀命中：BlockAllocator.match_prefix() → 省掉整块 prefill
   ▼
驱动线程 while True:  step_once()
   │   ├─ drain_copies()        把上一步 CoW 的拷贝真正落显存
   │   ├─ reap_timeouts()       超时请求踢掉、块归还
   │   ├─ Scheduler.step()      决定这一步喂谁、喂几个 token
   │   ├─ PagedEngine.decode()  一次 forward（可选：整步 CUDA Graph 重放）
   │   ├─ commit_prefix_incremental()  新写满的块立刻进哈希表（并发命中靠它）
   │   └─ _sync_all()           搬 token、记 TTFT/ITL/E2E、更新 gauge
   ▼
Handle.tokens ──► SSE 帧 ──► 客户端
```

三个刻意的设计选择（和 vLLM 的差别都在这里）：

1. **准入不为抢占腾地方**。为准入去抢别人会演变成"新来的抢 A、A 又抢回来"的抖动，
   一步也推进不了。抢占只发生在"已在跑的批需要更多块"时。`_selftest.py` 里那条
   "14 步不收敛"的用例就是为了钉住这一点。
2. **抢占一律 recompute**，不做 swap：swap 要多一份 CPU↔GPU 拷贝和宿主内存池，
   8 GB 单卡上省不下什么，却多一条出错路径。
3. **decode 永远按 `max_rows` 行算**。图的 batch 维在捕获时定死，空槽位填**草稿块**
   （`scratch_block = num_blocks`，`seq=1`），否则填充行会写进别人的 KV 或除零。

---

## 4. 实测

### 4.1 decode 一步：eager/graph × 1 行/16 行（`_w25_rows.py`，同进程）

|  | 1 行 | 16 行 |
| --- | --- | --- |
| eager | **21.152 ms** | 25.584 ms |
| CUDA Graph | **6.617 ms** | 9.411 ms |

三笔账：

- **图对单行 = 3.20×**（21.152 → 6.617 ms）。省的是 CPU 派发，不是 GPU 计算：
  eager 一步要发 1800+ 个 kernel（M0 数的 1851 个 ATen 算子），图里只有一次 replay。
- **16 行只比 1 行慢 1.42×**（6.617 → 9.411 ms），所以按 `max_rows` 补零的代价是
  "多 42% 的时间换固定的 batch 维"。分摊到 token：1 行 6.617 ms/token，
  16 行 **0.588 ms/token（11.3×）**。
- **16 行时图上图下 = 2.72×**（25.584 → 9.411 ms）。为什么不是 3.20×：行数多了以后
  GPU 计算开始占主导，CPU 派发那部分能被掩盖掉一部分。

#### 4.1b 多尺寸图：一张图通吃是浪费（`_w25b_multisize.py`，同进程交替测量）

上表最后一行暴露了一个反过来的浪费：图的行数是**形状**，捕获时定死，所以只有一张
16 行图时，**1 行也要算满 16 行**。改成 1/2/4/8/16 各捕获一张、按"最小能装下的尺寸"
路由之后（`engine.py::capture()` 默认就做这件事，与 vLLM 启动日志里的
`Capturing CUDA graphs (decode, FULL): 5/5` 是同一个做法）：

| 行数 | 单张 16 行图 | 1/2/4/8/16 各一张 | 收益 |
| --- | --- | --- | --- |
| 1 | 8.905 ms | **6.336 ms** | **1.41×** |
| 2 | 9.289 ms | **6.377 ms** | **1.46×** |
| 3（路由到 4 行） | 8.904 ms | **6.574 ms** | 1.35× |
| 4 | 9.095 ms | **6.566 ms** | 1.39× |
| 8 | 8.800 ms | **7.437 ms** | 1.18× |
| 16 | 9.247 ms | 9.086 ms | 1.02×（同一张图，等价性自检） |

最后一行是这套测量的自证：16 行两栏走的是**同一张图**，差 1.02× 就是噪声下限。
服务端看到的是 c=1 **128.6 tok/s、ITL p50 5.19 ms**（单图时 81.1 / 10.27 ms，1.59×）；
c=8 480.9 tok/s（433.3，1.11×）—— 并发越高，路由到的图越大，收益越接近 1。

### 4.2 serving 吞吐（闭环 16 并发、192 条请求、`_w5_saturate.sh`）

| | 吞吐 | ITL p50 | 说明 |
| --- | --- | --- | --- |
| eager | 410.2 tok/s | 29.9 ms | 834 步 |
| `--graph` | **875.0 tok/s** | **10.97 ms** | 831 步 |

**2.13×**。两者步数几乎相同（834 vs 831）、每步产 14.8 token（≈`max_running 16`），
说明**图不改步数、只改每步成本**。此刻上限已被 prefill 拖住：
`wall 14.04 s ÷ 831 步 = 16.9 ms`，而 decode 步本身只有 11 ms。

开环扫描（eager）：qps=4 → 90.4 tok/s、TTFT p50 135 ms；qps=16 → 321.8 tok/s、
TTFT p50 373 ms、ITL p50 56.5 ms。**过载时先坏的是排队延迟，不是单步速度。**

### 4.3 前缀缓存（24 条共享 512 token 前缀，qps=4，同一次运行内 A/B）

| | 命中 token | TTFT p50 | TTFT p99 | E2E p99 | 吞吐 |
| --- | --- | --- | --- | --- | --- |
| 开 | **11776**（=23×512） | 42.1 ms | **72.8 ms** | **730 ms** | 132.9 tok/s |
| 关 | 0 | 54.0 ms | **469.9 ms** | 1352 ms | 133.2 tok/s |

**前缀缓存买到的是尾延迟**（p99 TTFT 6.5×、E2E p99 1.85×），吞吐几乎不动 ——
因为吞吐由 decode 决定，而缓存只省 prefill。

配套的一条设计教训：第一版**只在请求结束时登记哈希**，于是 12 条同前缀请求同时到达时
命中恒为 0（它们互相看不见对方还没结束的块）。改成 `commit_prefix_incremental()`：
块一写满就进表，滚动哈希与已登记块数挂在请求上（避免每步 `O(全文)` 重算）。

### 4.4 int8 KV（`_w15_int8.py`，`--kv-dtype int8`）

| 账 | 数字 |
| --- | --- |
| 显存 | fp16 池 48.19 MiB → int8 **24.09 MiB（2.00×）**，同样显存多装 2 倍 token |
| 精度（greedy 逐位一致） | **96/96 = 100%**（4 条 prompt × 24 token） |
| 精度（teacher-forced） | top-1 **97.7%** · top-5 **100%** · logits 相对误差 **5.52%** · KL **0.0167** |
| 速度（单行 decode） | fp16 22.05 → int8 24.60 ms/步 = **0.896×（更慢）** |

**为什么更慢还要做**：单行 decode 是**权重带宽 bound**（942 MB/步），KV 只占几十 MB，
量化 KV 省不下时间；它的价值在"同样显存能同时装 2 倍的 KV"，也就是支撑更高并发。

标定这件事本身有个坑，值得单独记：`per-layer` 标量 scale 会被 K 的离群通道撑爆
（实测某层 `|K|max = 223`，步长 1.75，正常值只剩 5 个量化格 → attention 输出误差 17%、
整句退化成"请请开始请开始"）。改成 **per-channel（每层每头每通道一个 scale）** 后，
量化往返误差 0.21–0.75%，attention 输出误差 1.55–2.88%（同幅度高斯噪声对照 1.26–2.55%，
比值 1.13×，属于正常放大）。

**标定样本长度比粒度还重要**：10 token 的样本会让 V 的 absmax 被低估，实测 V 往返误差
11%、截断率 13%；换成约 200 token 的样本后降到 1.4%、1.1%。所以默认 `--calib-prompt`
就是长文本，短于 64 token 会在标定时打印警告（`_w20_gran.py` 是四象限实验脚本）。

**并发下的 int8（`_w27_int8_serving.sh`，同一脚本内先后跑，2048 块 × 16 token、
16 并发 × 192 请求 × max_new 64）**：

| 账 | fp16 | int8 | 差 |
| --- | --- | --- | --- |
| KV 池 | 384.2 MiB | **192.1 MiB** | 省一半 |
| 吞吐 | 920.4 tok/s | 862.3 tok/s | **0.94×** |
| ITL p50 | 10.64 ms | 10.91 ms | +2.5% |
| TTFT p50 | 119.6 ms | 120.9 ms | +1% |
| 调度步数 | 1712 | 1939 | +13% |

两个值得注意的地方：

1. **步数多了 13%**，不是持平。int8 池的 prefill 走 `gather_sdpa`（先 gather 再反量化，
   比 Triton `paged_prefill` 慢），于是 chunked prefill 的切分变了、prefill 事件变多。
   所以"int8 只是每步多一点算术"这个直觉在这里不成立——它连**调度轨迹**都改了。
2. **`/metrics` 报的 TTFT (31.5 ms) 和客户端报的 (119.6 ms) 差 3.8×**。
   我一开始以为是指标算错，写了 `_w28_metric_check.py` 在进程内直接对：
   32 条请求逐条 `h.ttft_ms` 中位 **592.65 ms** vs `lat_ttft.summary()['p50']` **592.65 ms**
   —— 指标与逐请求口径**完全一致**。差的是客户端：16 条 SSE 流由一个 asyncio
   事件循环解析，满负载时"收到第一帧"的时间被它自己的调度推迟了几十毫秒。
   结论：**并发下以服务端指标为准，客户端分位只能用来比相对值**。

**池的 dtype 只由 `kv_dtype` 决定，从构造那一刻就是**（`_w50_pool_dtype.sh` 三条断言）：
`PagedEngine(kv_dtype="int8")` 构造出来就是 int8 池，`kv_mib()` 与 `describe()` 不会和
真实占用打架；唯一例外是 `calibrate()` 期间——它临时换成 fp16 池量 absmax（拿 int8 池
标定等于自己标自己），结束后立刻换回。没标定的 int8 引擎不会静默跑出结果：`_scales()`
在前向的第一步就抛 `int8 KV 还没标定：先调 engine.calibrate(prompt)`。

这个约束是补上去的。原来 `__init__` 里写死 `self.kv_dtype = "fp16"`，于是"int8 引擎"
在标定前其实是 fp16 池、却按 int8 报显存账——任何"构造完先看一眼显存"的代码都会被这层
影子状态骗到（是 `_w50_pool_dtype.sh` 的断言把它逼出来的）。

### 4.5 桩引擎的调度行为（无卡可复现，`run_bench.py --engine fake`）

| qps | tok/s | TTFT p50 | TTFT p99 | ITL p50 |
| --- | --- | --- | --- | --- |
| 1 | 63.0 | 30.1 | 43.0 | 6.45 |
| 4 | 238.0 | 33.5 | 61.8 | 6.46 |
| 16 | 775.6 | 34.0 | 61.6 | 6.56 |
| 64 | 1015.5 | **412.3** | **1356.8** | 6.59 |

桩引擎的常数是写死的（prefill 20 ms + 0.06 ms/token，decode 6 ms/步），
所以这张表**只说明调度器行为**，不是模型性能。

### 4.6 真引擎的到达率扫描（`run_bench.py --engine real`，长度抽自对数正态）

prompt 中位 96（16–384）、输出中位 64（16–160）、Poisson 到达、每档 64 条、
`--graph`、前缀缓存开、2048 块 × 16 token：

| qps | tok/s | TTFT p50 | TTFT p99 | ITL p50 | E2E p99 |
| --- | --- | --- | --- | --- | --- |
| 1 | 57.0 | 33.2 | 50.0 | 9.80 | 1299.8 |
| 4 | 220.8 | 37.9 | 66.9 | 9.80 | 1349.6 |
| 16 | 769.9 | 39.8 | **249.8** | 9.96 | 1955.3 |

两点值得单独说：

1. **这张表的第一版是错的，错在没预热。** 第一次跑出来 qps=1 的 TTFT p50 是
   **201.2 ms**，而 qps=4 只有 38.6 ms —— "请求越少越慢"显然不合理。于是把
   `--qps 1,1` 连着跑两遍（同一进程、同一份引擎）：第一遍 p50 **117.7**、
   第二遍 **33.0**。结论是第一次前向要付 cuBLAS 启发式 / Triton autotune /
   显存池增长，**这是一次性成本，不该算进任何一个请求的 TTFT**。
   修法是给 `run_bench.py` 加 `--warmup N`（默认 2，用与真实负载不同的 token 预热，
   避免把前缀缓存预热掉——否则真实负载的第一批请求会白捡一次命中，同样是假数字）。
   `--warmup 0` 保留下来专门用来复现这个陷阱。
2. **qps=16 的 p99 (249.8 ms) 是排队，不是变慢**：p50 仍 39.8 ms。
   同一时刻最多 16 条在跑，第 17 条要等一个 prefill 窗口 —— 这正是
   §4.5 里桩引擎在 qps=64 时 TTFT 跳到 412 ms 的同一个机制。

### 4.7 prefill 块大小 × 准入模式：把"固定开销"从现象变成参数（`_w34c_order.sh`）

p5 里连续批处理只测出 1.00–1.05×、分块 prefill 反而是 7 倍代价，看起来像
"这两项优化没用"。真实原因是 **prefill 块太小**：p5 按 68 token/块切，
每次调用的固定开销（Python + ATen 派发，与 token 数几乎无关）被摊到 68 个
token 上，占比 95%。

先把固定开销测出来（`_w32_prefill_F.py`，单行、p6 的真实 Triton 分页 prefill）：

| T（一次喂多少 token） | 64 | 128 | 256 | 512 | 1024 |
| --- | --- | --- | --- | --- | --- |
| 耗时 ms | 31.75 | 31.77 | 32.61 | 41.78 | 57.84 |
| ms/token | 0.496 | 0.248 | 0.127 | 0.082 | 0.057 |

同样 1024 个 token：一次喂完 **57.84 ms**，分 16 次喂 **542.37 ms**（**9.38×**）。
反解两项模型 **F ≈ 32.3 ms/次调用、c ≈ 0.025–0.031 ms/token**（T=1024 上零残差）。

> 顺带更正一条我自己的错误假设：p6 的 prefill 换成 Triton 之后，F **没有变小**
> （32.3 ms，比 p5 的 26 ms 还大）。F 的主体是**框架每层的 Python/ATen 派发**，
> 与 attention kernel 怎么写几乎无关 —— 所以 p5 的 26 ms 可以放心套到 p6 上。

然后用大块重测这 2×2（48 条同时到达、prompt 中位 512、输出 8–128、`--graph`、
max_running 16、2048 块）。同一配置跑两轮、顺序相反，取两轮的中位：

| 组 | chunk | 准入 | tok/s（两轮） | 步数 | ITL p50 |
| --- | --- | --- | --- | --- | --- |
| A | 2048 | continuous | 413.5 / 469.3 | 172 | 12.3 / 10.7 |
| B | 2048 | wave | 347.0 / 332.5 | 263 | 10.5 / 10.8 |
| C | 512 | continuous | 316.8 / 336.2 | 182 | 11.7 / 12.9 |
| D | 128 | continuous | **108.2 / 183.1** | 259 | **71.0 / 39.5** |

三条结论：

1. **括号的收益要在大块下才出现**：A/B = 441/340 ≈ **1.30×**，而 p5 在 68 token
   块下只有 1.00–1.05×。机制不是"波次省了 prefill 调用"（本项目的 prefill 是
   逐条串行的，两种模式下都是 48 次），而是 **波次的尾巴会空槽**：B 用了 263 步、
   A 只用 172 步，差的 91 步 × ~11 ms ≈ 1.0 s，正好等于两者墙钟之差。
2. **块越小越贵**：A/C = 1.35×、C/D = 2.3×、A/D ≈ 3.0×；D 的 ITL p50 涨到
   40–71 ms，因为一次 512 token 的 prompt 被切成 4 次调用，每次都把 decode
   挡住一个 F（32 ms）。这就是 p5 §M4 里"切 15 块贵 7 倍"的同一条曲线。
3. **同配置两轮之间的漂移本身就有 6–69%**（D 最明显），所以上表只做组内相对
   比较，且 A/B、A/C 的差距（1.3–1.35×）大于 A 组自身的漂移（13%）。

> 对照组也踩过坑：`wave` 的第一版把判断写在准入循环**里面**，效果是"每准入
> 一条就 break"，一波只跑 1 条 —— 48 条请求耗了 **1778 步**、88 tok/s。
> 它不报错，只是慢，而且"波次本来就慢"听上去完全合理。现在 `_selftest.py`
> 有一条 `test_admit_mode_wave` 钉住"一波应一次塞满 max_running 条"。

---

## 5. 与 vLLM 的五条差异（以及各自的代价）

读完 vLLM 的 `core/scheduler.py` 与 `v1/core/block_pool.py` 之后逐条对比：

| # | vLLM | 本项目 | 代价 / 收益 |
| --- | --- | --- | --- |
| 1 | 抢占**可能**在准入时发生 | 准入不抢占，只有"在跑的批"要扩块时抢 | 少抖动与饿死；重请求可能在队列里等更久 |
| 2 | 支持 recompute 与 swap | 只有 recompute | 少一条出错路径；长 prompt 被抢占后重算很贵 |
| 3 | block size 默认 16，可 per-request 不同 | 全局固定 16 | 简单；短请求内碎片（P=20 时浪费 37%） |
| 4 | 前缀缓存 = 块哈希链 + **LRU 淘汰** | 哈希链做了，**没有 LRU** | 长期跑会占住块；短时压测够用 |
| 5 | 调度与执行解耦（`SchedulerOutput` + worker） | 单线程"调度→执行→同步" | 少了流水线重叠，状态机简单得多 |

两条更本质的差异，写在这里避免被误读成"我实现了 vLLM"：

- vLLM 的 attention backend 有 FlashAttention / FlashInfer / Triton 多套可切；
  这里只有一套 Triton kernel（decode / prefill / int8 decode），性能与 FlashInfer 差一档（**没测，不敢报数**）。
- 没有 TP/PP、投机解码、结构化输出、LoRA 热插拔。

---

## 6. 八个缺口 → 文件 → 验收

| # | 缺口 | 实现 | 验收（实测） |
| --- | --- | --- | --- |
| 1 | HTTP + streaming | `server.py`、`protocol.py` | `_w24_fake_server.sh` 15 项全过；`X-Accel-Buffering: no` 防假流式 |
| 2 | 真实负载 | `workload.py`（对数正态长度 + Poisson 到达 + `--shared-prefix`）、`client.py --dataset` | 4.2 / 4.3 两张表 |
| 3 | 在线可观测 | `stats.py` + `/metrics`（ttft/itl/e2e/queue 分位、前缀命中、KV 占用率、步耗时直方图） | `_selftest_runtime.py` 逐行校验 Prometheus 文本格式 |
| 4 | 抢占与准入 | `scheduler.py::_preempt_one / _ensure_capacity` | 抢占 3 次后输出与不抢占**逐 token 一致** |
| 5 | 真分配器 | `blocks.py`（free list + refcount + CoW + 链式哈希 + 增量登记） | CoW 在 `fork(beams=4)` 触发 2 次拷贝；`check_invariants` 抓出过"块二次发出" |
| 6 | 读 vLLM 源码 | 第 5 节 | 5 条差异 + 各自代价 |
| 7 | KV 量化 | `kvquant.py` + `paged_attn._paged_decode_q8` + `engine.calibrate()` | 4.4 三本账 |
| 8 | 部署外壳 | `Dockerfile`、`Dockerfile.fake`、`docker-compose.yml`、`run_server.sh` | 假镜像 **17 项全过**（构建/非 root/HEALTHCHECK/SSE/指标/SIGTERM）；**真 GPU 镜像 11.6 GB 构建成功、容器内真模型 + CUDA Graph 全链路全过**（`_w30` / `_w31`，见 1.4） |

---

## 7. 已知限制（按"被追问时会疼"排序）

0. **多请求并行时不逐位可复现**（§0.5）：8 条同跑时，eager 连跑两遍的 token 吻合率
   只有 7%–27%，图与 eager 的差异也在这条带子里。单条请求稳定，所以这是"一波内并发"
   的缺陷，根因已收窄到 decode 分支写 KV 与 Triton kernel 读池这一段，未修。
1. **prefill 没有批量化**：每条请求单独 prefill。3 条 60-token prompt 的 TTFT 是 3×23.6 = 72 ms，
   而不是一次 23.6 ms。p5 的 M2b 里做过 `admit_many`，这里为"一行一块表"的简单性没接。
2. **没有 LRU 淘汰**：前缀缓存只增不减（第 5 节第 4 条）。
3. **block size 全局固定**：容量按 16 对齐，P=20 浪费 12（37%）、P=100 浪费 12（11%）、
   P=1000 浪费 8（0.8%）。
4. **没有 swap**：长 prompt 被抢占 = 整条重算。
5. **`max_rows` 与 `num_blocks` 一起决定并发上限**；`RuntimeConfig.check()` 只拒绝必然 OOM
   的组合，没有"按显存自动推 `max_rows`"。
6. **kernel 没对齐 FlashInfer**：只做到与 dense SDPA 打平（p5：1.07×/0.98×）、
   比 `gather+SDPA` 快 3.44×。
7. **int8 KV 单行更慢**（0.896×）。想要它变快，必须让 KV 读取在步时间内占更大比例，
   也就是高并发（未测，因为要先把 4.2 的 prefill 瓶颈压下去）。

---

## 8. 复现（全部命令）

```bash
# ── 零依赖：任何机器 ───────────────────────────────
python _selftest.py                 # 10 例
python _selftest_runtime.py         # 12 例
python _w23_check.py                # 17 项静态接线检查
python run_bench.py --engine fake --qps 1,4,16,64 --requests 40
bash   _w24_fake_server.sh          # HTTP/SSE/指标/退出（桩引擎，无 GPU）

# ── 需要 GPU + triton ─────────────────────────────
M=~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae55*
bash _w14_regress.sh                          # 三层回归：纯 Python + kernel + 真模型
~/.venvs/torch/bin/python _w25_rows.py --model $M      # 4.1 的 2×2
~/.venvs/torch/bin/python _w15_int8.py --model $M      # 4.4 三本账
~/.venvs/torch/bin/python _w17_logits.py --model $M    # prefill logits 对比
~/.venvs/torch/bin/python _w18_iso.py --model $M       # 量化三段隔离 + 噪声对照
~/.venvs/torch/bin/python _w20_gran.py --model $M      # 标定粒度 × 样本长度 四象限
~/.venvs/torch/bin/python run_bench.py --engine real --model $M --graph \
    --qps 1,4,16 --requests 64 --prompt-median 96 --prompt-max 384 \
    --output-median 64 --out /tmp/bench_real.json      # 4.6 的到达率扫描

# ── 服务 + 压测 ───────────────────────────────────
bash run_server.sh --graph                    # 或 --kv-dtype int8
python client.py --url http://127.0.0.1:8000 --mode open --qps 8 --requests 64
bash _w5_saturate.sh                          # 4.2 的闭环饱和（eager/graph 各一次）
bash _w13_incr.sh                             # 4.3 的前缀缓存 A/B
bash _w27_int8_serving.sh                     # 4.4 的并发 int8 对照（fp16 vs int8）
~/.venvs/torch/bin/python _w28_metric_check.py # 核对 /metrics 分位 = 逐请求 ttft_ms
bash _w50_pool_dtype.sh                       # 池 dtype 三断言（int8 构造即 int8 / 标定临时 fp16 / fp16）

# ── 容器 ─────────────────────────────────────────
bash _w26_docker_fake.sh                      # 无 GPU 镜像：构建+起容器+17 项检查（已验）
bash _w21_docker_probe.sh                     # GPU 容器前置条件自查（本机缺 nvidia toolkit，走 /dev/dxg）
bash _w30_docker_gpu.sh                       # 真 GPU 镜像：构建 1096 s + 容器内版本/10 节自检+桩引擎（已验）
bash _w31_gpu_serve.sh                        # 容器里起真引擎，验到 SSE 逐 token（已验，1.4）

~/.venvs/torch/bin/python _w32_prefill_F.py --model "$M"   # 反解 prefill 的 F 与 c（4.7）
bash _w34c_order.sh                           # 块大小 × 准入模式 2×2，两轮逆序（4.7）
```

### 文件索引

| 文件 | 行数 | 职责 |
| --- | --- | --- |
| `blocks.py` | 355 | 物理块池：refcount、free list、CoW、链式哈希前缀缓存（含增量登记） |
| `scheduler.py` | 586 | 调度器：准入（continuous/wave）、chunked prefill 预算、抢占（recompute）、beam fork |
| `runtime.py` | 501 | 生命周期：提交/超时/取消/记账/指标/驱动线程 |
| `stats.py` | 282 | 分位数、滑动窗口速率、Prometheus 文本渲染 |
| `workload.py` | 156 | 长度分布（对数正态）、Poisson 到达、生成请求 |
| `protocol.py` | 129 | SSE 帧与 OpenAI 响应体（纯函数，可单测） |
| `kvquant.py` | 208 | KV 显存账、per-channel INT8 标定、粒度选择 |
| `calib_text.py` | 46 | 标定样本（短/长两档 + 长度阈值，附四象限实测表） |
| `paged_attn.py` | 598 | Triton kernel：decode / decode-int8 / prefill + 写入 + gather 兜底 |
| `engine.py` | 557 | Qwen2.5 + 分页池 + 可选整步 CUDA Graph + `patch()/unpatch()` |
| `server.py` | 374 | FastAPI：流式/非流式、`/metrics`、`/v1/stream`、`--engine fake`、预热 |
| `client.py` | 214 | 异步压测客户端（open/closed loop，读 SSE 计时） |
| `run_bench.py` | 321 | 到达率→吞吐→尾延迟扫描；`--engine fake` 可无卡跑 |
| `_selftest.py` | 516 | 纯 Python：分配器/调度/前缀/抢占/波次准入/CoW/失败路径 |
| `_selftest_runtime.py` | 390 | 纯 Python：SSE 分帧/EOS/取消/超时/异常/指标格式 |
| `_selftest_kernel.py` | 432 | GPU：10 节（块表/kernel 对拍/prefill causal/int8/图/真模型逐位/int8+图/多尺寸路由） |
| `_p0_profile.py` | 286 | 第 1 步：未优化路径的 profile（CPU 侧算子表 / 阶段墙钟 / 图消融 / GPU 利用率） |
| `_p1_gpu_opt.py` | 144 | 第 3 步：eager → 图 → compile+图，三个 arm 同进程，同进程逐步对照 |
| `_p2_sched.py` | 229 | 第 4、5 步：L0–L5 逐级优化（同一份负载、同一个引擎），L5 = compile(decode)+图 |
| `_p3_bitexact.py` | 99 | 复现性调查：eager 三遍 / 单尺寸图 / 多尺寸图 的 token 吻合率（§0.5 的表） |
| `_p5_rtdet.py` | 73 | 单请求 vs 八请求：单请求三次完全一致，八请求三次全不同 |
| `_p7_kernel_det.py` | 81 | 冻结状态连跑同一前向：默认非确定、开 `use_deterministic_algorithms` 后逐位相同 |
| `_p11_layer_diff.py` | 83 | 逐层比 hidden states，定位到 `L0.attn` 先分叉（层前 norm 逐位相同） |
| `_p10_matmul_det.py` | 54 | 排除 cuBLAS：`matmul` 与 `F.linear` 四个真实形状各 60 次，0/60 不同 |
| `_p13_pool_diff.py` | 92 | 两遍之间 KV 池 diff：哪些格子被改写（slot 号、块号、涉及层） |
| `_p16_batch_sweep.py` | 188 | decode 行数扫描：行数上去一步也变长，摊到每行没变（§0.6 ①） |
| `_p17_prefill_batch.py` | 126 | 批量 prefill：4/8/16 行 85.64/170.31/346.25 ms → 25.95/36.13/55.14 ms |
| `_p18_prefill_where.py` | 159 | 16 行 prefill 的时间去哪了：逐行写 KV 34–35 ms vs 一次索引 0.6 ms |
| `_p19_step_host.py` | 164 | 步内分解（decode / prefill_rows / 主机段）+ 48/96/144 行并发扫描 |
| `_p20_prefix_equiv.py` | 66 | `_adopt_prefix` 的等价性：同 prompt 连生成 3 次，token 全一致 |
| `_p21_stage_cost.py` | 95 | decode 的三段成本：staging / `tolist` / 图，证明主机侧没剩什么 |
| `_p22_limit.py` | 210 | 极限测试：五条优化全开，只改并发（每档新建 runtime），含图粒度坑 |
| `_p22_sweep.sh` | 11 | 上者的批量调用（三个并发 × 两轮） |
| `_p23_scale.py` | 328 | 并发扫描 + FLOP 总账 + 时钟标定归一化（§0.6 末尾那张表） |
| `_p24_clocks.py` | 69 | 边烧 2048³ 边采 SM 时钟/功耗/温度，证明降频是最大噪声源 |
| `_p25_shape.py` | 72 | 形状上限：cuBLAS 在 M=64…2048 下的 TFLOP/s，以及一步的理论时间 |
| `_p26_step_breakdown.py` | 100 | 一步 decode 拆四段：staging / replay / 分页注意力（24%）/ 其余 |
| `_show_scale.py` | 34 | 把 `data/scale_*.json` 打成表，不重跑 |
| `_w27_int8_serving.sh` | 63 | 并发下 fp16 vs int8 的三本账（池/吞吐/ITL/步数） |
| `_w28_metric_check.py` | 34 | 进程内核对 `/metrics` 分位与逐请求 `ttft_ms` 是否同口径 |
| `_w32_prefill_F.py` | 142 | 反解 prefill 的固定开销 F 与每 token 成本 c（同 1024 token 的 1 次 vs 16 次） |
| `_w33_cpu_check.py` | 100 | 用 enq/gpu/wall 三分解尝试判定 F 是 CPU 还是 GPU（含"该方法为何无效"的记录） |
| `_w34c_order.sh` | 52 | 块大小 × 准入模式 的 2×2，两轮逆序跑，同时打印步数与抢占 |
| `_w34_bigprefill.sh` | 60 | 96 条 × 1024 token 的突发版 2×2（TTFT 全被排队主导，留作对照） |
| `_w34b_bigprefill2.sh` | 43 | 48 条 × 512 token 的平衡版 2×2 |
| `_w25b_multisize.py` | 109 | 单尺寸 vs 多尺寸图，同进程交替测每档步时 |
| `_w40_vllm_bench.py` | 228 | 同一份负载分别打我们与 vLLM（closed/open，双协议） |
| `vllm-baseline.md` | 127 | 与 vLLM 的同卡对比、五个部署障碍、差距拆解 |
| `_w44_serve_multi.sh` | 39 | 服务端多尺寸图的三档负载（c=1 / c=8 / qps=8） |
| `_w45_finalize.sh` | 25 | 提交前四连：纯 Python / GPU 10 节 / 17 项接线 / pyright |
| `_w46_check10.sh` | 46 | 容器内第 10 节（多尺寸图）是否真的通过 |
| `_w50_pool_dtype.sh` | 48 | 池 dtype：int8 构造即 int8、标定期间临时 fp16、fp16 构造即 fp16 |
| `_w26_docker_fake.sh` | 132 | 无 GPU 容器全链路：构建 / 非 root / HEALTHCHECK / SSE / 指标 / 优雅退出 |
| `_w30_docker_gpu.sh` | 145 | 真 GPU 镜像：组上下文 / 构建 / 容器内版本与 10 节自检（判退出码）/ 桩引擎 |
| `_w31_gpu_serve.sh` | 123 | 容器内真引擎全链路：`/dev/dxg` 直通、模型挂载、SSE 分帧、指标、退出 |
| `Dockerfile` | 90 | 真 GPU 镜像（torch 2.11.0+cu128 + Triton + gcc，11.6 GB） |
| `Dockerfile.fake` | 57 | 不含 torch 的镜像外壳（部署面 17 项检查用它） |
