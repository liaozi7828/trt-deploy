# 与 vLLM 的同卡对比（RTX 5060 Laptop 8 GB / Qwen2.5-0.5B-Instruct / fp16）

这份文档只回答一个问题：**我们这套手写的分页 KV + Triton kernel + CUDA Graph，和 vLLM 差多少、差在哪。**

测量口径：同一个进程同一张卡、同一个模型权重、同一份 token-id 负载（prompt 中位 127–154 token、
输出 32 token、贪心）、两边都在测前各预热 16 条请求且不计入统计、先测我们再把我们杀掉再起 vLLM。

---

## 1. vLLM 能不能跑起来（这一步花了最久）

| 障碍 | 现象 | 处理 |
|---|---|---|
| PyPI 上的 vLLM 轮子按 CUDA 13 编译 | `cudaHostGetDevicePointer failed: CUDA driver version is insufficient` | 本机驱动 573.22 只到 CUDA 12.8，必须找 cu128 轮子 |
| 逐个版本查 `ldd` | 0.26 / 0.20 的 `_C.so` 都要 `libcudart.so.13` | 只有 **0.16.0** 要 `libcudart.so.12` → 选它 |
| 预编译 FlashAttention 的 PTX 太新 | `cudaErrorUnsupportedPtxVersion` | `--attention-backend TRITON_ATTN`（Triton 现场用本机 nvcc 12.8 编） |
| WSL 上 vLLM 默认把 pinned memory 判成不可用 | `RuntimeError: UVA is not available` | `VLLM_WSL2_ENABLE_PIN_MEMORY=1`（官方给的显式放行开关） |
| 首次压测 TTFT 出现 16 秒级尖峰 | 第一次遇到某形状要现编 Triton 内核 | 正式测之前先发 16 条预热请求 |

**必须说明的让步**：vLLM 这里跑的是 **TRITON_ATTN 后端**，不是它默认的 FlashAttention-2/3。
若 FA 能用，它的数字只会更好。所以下面的对比是「对我们有利」的方向。

---

## 2. 结果

三档负载，均为闭环 / 开环客户端，64 条请求（c=1 为 32 条）。

| 负载 | 我们的吞吐 | vLLM 吞吐 | 我们的 TTFT p50 / p99 | vLLM 的 TTFT p50 / p99 | 我们的 ITL p50 / p99 | vLLM 的 ITL p50 / p99 |
|---|---|---|---|---|---|---|
| 闭环 c=1 | **81.1** tok/s | 58.8 tok/s | 39.0 / 95.4 ms | **30.9 / 125.1** ms | 10.27 / 20.44 ms | **6.01 / 64.54** ms |
| 闭环 c=8 | 433.3 tok/s | **1121.5** tok/s | 104.7 / 265.2 ms | **53.0 / 61.5** ms | 10.44 / 84.29 ms | **4.91 / 18.79** ms |
| 开环 qps=8 | 248.8 tok/s | 237.6 tok/s | 50.0 / 59.7 ms | **46.6 / 78.4** ms | **10.32** / 45.29 ms | 14.71 / 37.30 ms |

一句话读法：**开环跟平、闭环 8 并发落后 2.6 倍、单请求两边的端到端相当（347 vs 364 ms）**。

> 上表是**改进前**的数字（当时我们只有一张 16 行图）。找到第一个可补的点之后
> 重测的结果在 §6。

---

## 3. 差在哪：我们自己做的两组对照

### 3.1 「16 行的图」在低并发下是浪费（已验证）

我们的 decode 图按 `max_rows=16` 捕获，低并发时空槽补零照样要算。把 `--max-running` 调小重测：

| 配置 | c=1 吞吐 | c=1 ITL p50 | c=1 E2E p50 | c=8 吞吐 | c=8 ITL p50 |
|---|---|---|---|---|---|
| max_running=16（16 行图） | 90.5 tok/s | 10.28 ms | 346.2 ms | 420.1 tok/s | 10.54 ms |
| max_running=8（8 行图） | 107.9 tok/s | 10.20 ms | 295.4 ms | 448.4 tok/s | 9.92 ms |
| max_running=1（1 行图） | **125.3 tok/s** | **5.20 ms** | **254.3 ms** | 127.4 tok/s（排队） | 5.27 ms |

→ 单行时 1 行图比 16 行图快 **2.0×**（5.20 vs 10.28 ms），这解释了 vLLM 为什么要给 1/2/4/8/16
各捕获一张图（它启动日志里 `Capturing CUDA graphs (decode, FULL): 5/5`）。
**但在 c=8 上 8 行图只从 433 提到 448（+3.5%）** —— 所以并发上去之后，账不在"补零"上。

### 3.2 c=8 差的那 2 倍在每步成本上
- 我们：一步约 9.9–10.5 ms（8 行 / 16 行几乎一样，因为权重 942 MB 主导）
- vLLM：一步 4.91 ms（同样是 8 行左右）

同一张卡、同一份权重、都开着 CUDA Graph，差的就是**一步里做了多少活**：vLLM 的融合更彻底
（注意力走 Triton/FlashInfer、RMSNorm 与 silu_and_mul 都是融合核），我们图里还是 1800 多个 ATen 算子
（这也是 `06-serving/README.md` §4.1 里 `1 行→16 行` 只涨 1.42× 的那个固定开销）。

---

## 6. 改进之后：多尺寸图（本文档最重要的部分）

§2 的表是"我们只有一张 16 行图"时的数字。§3.1 已经量出这个设计的浪费，
于是给 `engine.py::capture()` 加了"1/2/4/8/16 各捕获一张 + 按最小可容纳尺寸路由"。

**单步对照（同进程交替测量，`_w25b_multisize.py`）**

| 行数 | 单张 16 行图 | 多尺寸 | 收益 |
|---|---|---|---|
| 1 | 8.905 ms | **6.336 ms** | **1.41×** |
| 2 | 9.289 ms | **6.377 ms** | **1.46×** |
| 4 | 9.095 ms | **6.566 ms** | 1.39× |
| 8 | 8.800 ms | **7.437 ms** | 1.18× |
| 16 | 9.247 ms | 9.086 ms | 1.02× ← 同一张图，等价性自检 |

**服务端（同一份负载：prompt 中位 127–154、输出 32 token、贪心）**

| 负载 | 我们（单图） | 我们（多尺寸） | vLLM 0.16 |
|---|---|---|---|
| 闭环 c=1 吞吐 | 81.1 tok/s | **128.6 tok/s** | 58.8 tok/s |
| 闭环 c=1 ITL p50 | 10.27 ms | **5.19 ms** | 6.01 ms |
| 闭环 c=1 E2E p50 | 347 ms | **245.7 ms** | 363.6 ms |
| 闭环 c=8 吞吐 | 433.3 tok/s | **480.9 tok/s** | **1121.5 tok/s** |
| 闭环 c=8 ITL p50 | 10.44 ms | 9.80 ms | **4.91 ms** |
| 开环 qps=8 吞吐 | 248.8 tok/s | **251.7 tok/s** | 237.6 tok/s |

结论变了三句：

1. **单请求这一档从落后变成领先**：128.6 tok/s 对 58.8，ITL 5.19 对 6.01 ms。
2. **8 并发仍有 2.33 倍差距**（480.9 vs 1121.5），但原因更具体了：我们一步 9.8 ms，
   它 4.91 ms —— 同为 8 行、同开着图，差在"一步里做了多少活"（它 RMSNorm、
   `silu_and_mul`、注意力都是融合核；我们图里还是 1800 多个 ATen 算子）。
3. **下一步该补的是算子融合，不是调度**。这与我一开始猜的"分页/调度有差距"相反 ——
   数据把猜测换成了证据。

## 4. 结论（可以直接背的三句）

1. **能对上**：开环 8 qps 下我们 248.8 tok/s，vLLM 237.6 tok/s；单请求端到端 347 vs 364 ms。
2. **会落后**：闭环 8 并发落后 2.6×（433 vs 1121），原因是每步 10.4 ms vs 4.9 ms，不是调度、不是分页。
3. **知道怎么补**：①按 1/2/4/8/16 各捕获一张图（我们已实测单行能快 2.0×）；②减少一步内的算子个数（融合）。

## 5. 复现

```bash
# 我们的服务
python server.py --model <Qwen2.5-0.5B-Instruct 目录> --port 8000 \
    --num-blocks 2048 --max-running 16 --max-prefill-tokens 1024 --graph

# vLLM（0.16.0 + cu128 轮子 + Triton 注意力后端）
VLLM_WSL2_ENABLE_PIN_MEMORY=1 \
python -m vllm.entrypoints.openai.api_server --model <同一个目录> \
    --served-model-name qwen --port 8001 --max-model-len 1024 \
    --max-num-seqs 16 --gpu-memory-utilization 0.85 --attention-backend TRITON_ATTN

# 同一份负载脚本，换个 --base 与 --protocol
python _w40_vllm_bench.py --base http://127.0.0.1:8000 --protocol ours \
    --mode closed --concurrency 8 --requests 64 --max-new 32
python _w40_vllm_bench.py --base http://127.0.0.1:8001 --protocol openai \
    --mode closed --concurrency 8 --requests 64 --max-new 32
```
