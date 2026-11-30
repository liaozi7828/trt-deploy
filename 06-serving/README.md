> ← [返回主页](../README.md)　·　**项目⑥ LLM Serving 系统** ｜ [01](../01-resnet50-trt/README.md) · [02](../02-yolov8-trt/README.md) · [03](../03-gpt-trt/README.md) · [04](../04-bev-ops/README.md) · [05](../05-llm-serving/README.md) · [06](README.md)

# p6 · LLM serving 最小系统（手工实现，不依赖 vLLM）

把 p5 里那些"离线 benchmark 脚本"变成**一个有 HTTP 接口、有调度器、有指标、能容器化的服务**。
八个缺口（见 `README` 末尾的表）全部落在这里。

主模型：`Qwen2.5-0.5B-Instruct`（494 M 参数，fp16 权重 942 MB，12 KB KV/token）。
硬件：RTX 5060 Laptop 8 GB（26 SM，实测带宽 334 GB/s、fp16 算力 75 TFLOPS）。

---

## 1. 先说清楚哪些验过、哪些没验过

这张表是本文档最重要的部分。**没有 GPU 的机器上也能跑的部分，我是真跑过的；需要 GPU 的部分，代码写了但没在这台机器上跑过。**

| 模块 | 依赖 | 状态 | 怎么验的 |
| --- | --- | --- | --- |
| `blocks.py` 块分配器（refcount / CoW / 前缀缓存） | 无 | ✅ 验过 | `_selftest.py` 10 例，含"块被二次发出导致缓存失效"这条脏数据 bug |
| `sched.py` 调度器（continuous + chunked + 抢占） | 无 | ✅ 验过 | 同上：14 步完成、每步 ≤64 token、抢占 3 次后输出与不抢占**逐 token 一致** |
| `stats.py` / `workload.py` / `protocol.py` / `kvquant.py` | 无 | ✅ 验过 | `_selftest.py` + `_selftest_runtime.py` |
| `runtime.py` 生命周期（提交/超时/取消/记账/线程） | 无 | ✅ 验过 | `_selftest_runtime.py` 10 例，含 SSE 逐字节分帧、EOS 摘除、引擎抛异常不卡死 |
| `run_bench.py --engine fake` | 无 | ✅ 跑过 | 见第 4 节的表（fake 引擎：prefill 20 ms + 0.06 ms/token，decode 6 ms/步） |
| `paged_attn.py` Triton 分页 attention | triton + GPU | ⚠️ 未在本机跑 | `_selftest_kernel.py` 六个用例写好了，要在 WSL 里跑 |
| `engine.py` Qwen2.5 + 分页池 + CUDA Graph | torch + GPU | ⚠️ 未在本机跑 | 同上 |
| `server.py` FastAPI + SSE | fastapi | ⚠️ 未在本机跑 | 路由与参数用 `ast` 静态核对过；真跑要 `run_server.sh` |

**为什么敢这么分**：调度器、分配器、生命周期是"错了会静默给出错结果"的地方，所以全部抽成零依赖模块在这里真跑；kernel 和模型封装是"错了会崩/会数值偏"的地方，留给 GPU 那台机器，并附带能一次跑完的自检脚本。

---

## 2. 一条命令起服务

```bash
# 有 Docker：模型从宿主机挂进去，镜像里不放权重
MODEL_DIR=$HOME/models/Qwen2.5-0.5B-Instruct docker compose up

# 无 Docker
bash run_server.sh                      # 默认 $HOME/models/Qwen2.5-0.5B-Instruct

# 起来之后
curl -s localhost:8000/healthz
curl -sN localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{
  "model":"qwen","stream":true,
  "messages":[{"role":"user","content":"用一句话解释 KV cache"}],
  "max_tokens":32}'
```

`/v1/chat/completions` 是 OpenAI 兼容面（流式 SSE / 非流式都支持）；
`/v1/stream` 是**压测专用**接口，收发裸 token id、绕开 tokenizer —— 压测时 tokenizer
的开销不该混进调度器的延迟里。`/metrics` 是 Prometheus 文本格式，手写渲染，不依赖任何库。

---

## 3. 架构：一条请求的完整路径

```
HTTP POST /v1/chat/completions
   │  server.py：JSON → prompt ids（走 chat template）
   ▼
ServingRuntime.submit() ──► Scheduler.submit()      排队（FCFS 或 short_first）
   │                          │
   │                          ├─ 准入：块够不够？够就 alloc，不够就拒绝（不会抢正在跑的）
   │                          └─ 前缀命中：BlockAllocator.match_prefix() → 省掉整块 prefill
   ▼
驱动线程 while True:  step_once()
   │   ├─ drain_copies()        把上一步 CoW 的拷贝真正落到显存
   │   ├─ reap_timeouts()       超时的请求踢掉、块归还
   │   ├─ Scheduler.step()      决定这一步喂谁、喂几个 token
   │   ├─ PagedEngine.decode()  一次 forward（可选：整步 CUDA Graph 重放）
   │   └─ _sync_all()           搬 token、记 TTFT/ITL/E2E、更新 gauge
   ▼
Handle.tokens ──► SSE 帧 ──► 客户端
```

三个刻意的设计选择，和 vLLM 的差别都在这里：

1. **准入不为抢占腾地方**。为准入去抢别人，会演变成"新来的抢 A、A 又抢回来"的抖动，
   一步也推进不了（第一版就掉进这个坑，`_selftest.py` 里那条 14 步不收敛的用例抓住了它）。
   抢占只发生在"已经在跑的一批需要更多块"时。
2. **抢占一律 recompute**，不做 swap。swap 要额外的 CPU↔GPU 拷贝和一块宿主机内存池，
   在 8 GB 单卡上省不下什么，反而多一条出错路径。
3. **decode 永远按 `max_rows` 行算**。CUDA Graph 的 batch 维在捕获时定死，所以
   空槽位要填：填的不是真实请求的块，而是一个专门的 **草稿块**（`scratch_block = num_blocks`），
   `seq=1`。否则填充行会写进别人的 KV，或者让 `l_i = 0` 除零。

---

## 4. 实测（fake 引擎，无 GPU 也能复现）

`python run_bench.py --engine fake --qps 1,4,16,64 --requests 40 --out bench_fake.json`

| qps | 完成 | 拒绝 | tok/s | TTFT p50 | TTFT p99 | ITL p50 | E2E p99 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 40/40 | 0 | 63.0 | 30.1 | 43.0 | 6.45 | 1342.3 |
| 4 | 40/40 | 0 | 238.0 | 33.5 | 61.8 | 6.46 | 1476.9 |
| 16 | 40/40 | 0 | 775.6 | 34.0 | 61.6 | 6.56 | 1985.0 |
| 64 | 40/40 | 0 | 1015.5 | **412.3** | **1356.8** | 6.59 | 2377.7 |

读法：吞吐在 qps 16→64 之间饱和（776 → 1016 tok/s），而 **TTFT p50 从 34 ms 跳到 412 ms**，
ITL 几乎不动（6.5 ms）。这就是过载时的典型形状 —— **先坏的是排队延迟，不是单步速度**。
`E2E p99` 那 1.3–2.4 s 主要来自"排队 + 40 条请求的批次尾巴"，不是单条慢。

fake 引擎的常数是写死的（prefill 20 ms + 0.06 ms/token，decode 6 ms/步），
所以这张表**只说明调度器的行为**，不能当模型性能。真数字用 `--engine real` 跑。

---

## 5. 与 vLLM 的五条差异（以及各自的代价）

读完 vLLM 的 `core/scheduler.py` 与 `v1/core/block_pool.py` 之后，逐条对比：

| # | vLLM 的做法 | 本项目的做法 | 代价 / 收益 |
| --- | --- | --- | --- |
| 1 | 抢占**可能**在准入时发生（`_preempt` 由调度器在分配失败时触发） | 准入不抢占，只有"在跑的批"要扩块时抢 | 少了抖动与饿死，但重请求可能卡在队列里更久 |
| 2 | 支持 **recompute 与 swap** 两种抢占，按请求组配置 | 只有 recompute | 少一条出错路径；长 prompt 被抢占后重算很贵 |
| 3 | block size 默认 16，且 **per-request 可不同**（watermark 调优） | 全局固定 16 | 简单；短请求有内碎片（实测 8 行长度 20/37/48/192 时浪费 31%） |
| 4 | 前缀缓存用 **block hash 链 + LRU 淘汰**（`cached_block_hash_to_block`） | 哈希链做了，**没有 LRU 淘汰**：只在 `alloc` 重发时失效 | 少了淘汰策略，长期跑会占住块；本项目场景（短时压测）够用 |
| 5 | 调度与执行**解耦**（`Scheduler` 出 `SchedulerOutput`，worker 异步执行） | 单线程"调度→执行→同步"串行 | 少了流水线重叠（调度那几毫秒不重叠），但状态机简单得多 |

另外两条更本质的差异，写在这里避免被误读成"我实现了 vLLM"：

- vLLM 的 attention backend 有 FlashAttention / FlashInfer / Triton 多套并可切；
  这里只有一套 Triton kernel（decode + prefill），性能与 FlashInfer 差一档（没测，不敢报数）。
- vLLM 支持 TP/PP 多卡、投机解码、结构化输出、LoRA 热插拔；这里全都没有。

---

## 6. 八个缺口 → 落到哪个文件

| # | 缺口 | 实现 | 验收 |
| --- | --- | --- | --- |
| 1 | HTTP + streaming | `server.py`（`/v1/chat/completions` 流式/非流式、`/v1/completions`、`/v1/stream`）、`protocol.py` | `curl -N` 能看到逐帧到达；`X-Accel-Buffering: no` 防"假流式" |
| 2 | 真实负载 | `workload.py`（对数正态长度 + Poisson 到达 + `--shared-prefix`）、`client.py --dataset` | `run_bench.py` 的 qps 扫描表 |
| 3 | 在线可观测 | `stats.py` + `/metrics` | Prometheus 文本（本机渲染 22 行起，随 `status` 标签增长），`# HELP`/`# TYPE` 与数值格式在 `_selftest_runtime.py` 里逐行校验 |
| 4 | 抢占与准入 | `sched.py::_preempt_one / _ensure_capacity` | 抢占 3 次后**输出与不抢占逐 token 一致** |
| 5 | 真分配器 | `blocks.py`（free list + refcount + CoW + 链式哈希） | CoW 在 `fork(beams=4)` 时触发 2 次拷贝；`check_invariants` 抓出过"块二次发出" |
| 6 | 读 vLLM 源码 | 第 5 节 | 5 条差异 + 各自代价 |
| 7 | KV 量化 | `kvquant.py` + `paged_attn._paged_decode_q8` + `engine.calibrate()` | `_selftest_kernel.py` 用例 5（误差与截断率） |
| 8 | 部署外壳 | `Dockerfile` + `docker-compose.yml` + `run_server.sh` + `requirements-serving.txt` | `docker run --gpus all` 后 `curl /healthz` |

---

## 7. 已知限制（按"面试被追问时会疼"排序）

1. **prefill 没有批量化**：每条请求单独 prefill，所以 3 条 60-token prompt 的 TTFT 是
   3 × 23.6 = 72 ms，而不是一次 23.6 ms。p5 的 M2b 里做过 `admit_many`，这里为了
   "一行一块表"的简单性没接。
2. **没有 LRU 淘汰**：前缀缓存只增不减（见第 5 节第 4 条）。
3. **block size 全局固定**，短请求内碎片明显。纯算术：容量按 16 对齐，所以
   P=20 时容量 32（浪费 12，37%）、P=100 时容量 112（浪费 12，11%）、P=1000 时浪费 8（0.8%）。
   vLLM 让不同请求用不同 block size 就是为了压这个。
4. **没有 swap**：长 prompt 被抢占 = 重算整条，代价高。
5. **`max_rows` 与 `num_blocks` 一起决定并发上限**；`RuntimeConfig.check()` 会拒绝
   必然 OOM 的组合，但没有做"按显存自动推 max_rows"。
6. **kernel 性能没对齐 FlashInfer**：p5 测过它与 dense SDPA 打平（1.07×/0.98×），
   比 `gather+SDPA` 快 3.44×，仅此而已。
7. **全链路没在 8 GB 卡上跑过真实模型**：`engine.py` 与 `paged_attn.py` 只做了静态核对
   与自检脚本，第一次真跑大概率还要修 2–3 个形状/设备上的小错（p5 的经验值）。

---

## 8. 复现

```bash
# 零依赖（任何机器）
python _selftest.py                 # 10 例
python _selftest_runtime.py         # 10 例
python run_bench.py --engine fake --qps 1,4,16,64 --requests 40

# 需要 GPU + triton
~/.venvs/torch/bin/python _selftest_kernel.py --model ~/models/Qwen2.5-0.5B-Instruct

# 需要 GPU + torch + fastapi
bash run_server.sh
python client.py --url http://127.0.0.1:8000 --mode open --qps 8 --requests 64
```

文件索引：

| 文件 | 行数 | 职责 |
| --- | --- | --- |
| `blocks.py` | 239 | 物理块池：refcount、CoW、链式哈希前缀缓存、失效 |
| `sched.py` | 453 | 调度器：准入、chunked prefill 预算、抢占（recompute）、beam fork |
| `runtime.py` | 377 | 生命周期：提交/超时/取消/记账/指标/驱动线程 |
| `stats.py` | 228 | 分位数、滑动窗口速率、Prometheus 文本渲染 |
| `workload.py` | 121 | 长度分布（对数正态）、Poisson 到达、生成请求 |
| `protocol.py` | 86 | SSE 帧与 OpenAI 响应体（纯函数，可单测） |
| `kvquant.py` | 112 | KV 显存账、INT8 标定、为什么不做 per-block scale |
| `paged_attn.py` | 331 | Triton kernel：decode / decode-int8 / prefill + 写入与兜底 |
| `engine.py` | 270 | Qwen2.5 + 分页池 + 可选整步 CUDA Graph |
| `server.py` | 238 | FastAPI：流式与非流式、`/metrics`、`/v1/stream` |
| `client.py` | 165 | 异步压测客户端（open/closed loop，读 SSE 计时） |
| `run_bench.py` | 209 | 到达率→吞吐→尾延迟扫描；`--engine fake` 可无卡跑 |
| `_selftest.py` | 394 | 10 例：分配器/调度/前缀/抢占/CoW/失败路径 |
| `_selftest_runtime.py` | 276 | 10 例：SSE 分帧/EOS/取消/超时/异常/指标格式 |
| `_selftest_kernel.py` | 166 | 6 个主题 / 10 项检查（需 GPU）：块表可置换/行独立/kernel-vs-gather/写入位置/int8/图 |

