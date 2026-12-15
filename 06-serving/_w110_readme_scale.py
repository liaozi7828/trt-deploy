"""把 `_p100_int8_scaling.py` 的形状扫描写进 README §0.11（幂等）。"""
from pathlib import Path

README = Path.home() / "projects" / "repo" / "06-serving" / "README.md"
text = README.read_text(encoding="utf-8")

ANCHOR = "#### 一步真的快了（`_p80_decode_ab.py`，同进程、同一张图、交替）"
SEC = """#### 形状扫描：k/v 为什么亏、什么形状会赚（`_p100_int8_scaling.py`）

上一小节里"k/v 亏、gate/up 赚"只在 M=192、hidden 896 这一个形状上成立，读起来容易误以为
"把 M 加大或换大模型就好了"。这里把 M 从 64 扫到 2048，再换 7B / 8B / 70B 的 k/v 形状
（N = KV 头数 × head_dim，K = hidden），同一进程、每格 CUDA Graph 回放、3 轮中位，表里是
**int8 合计 / fp16 的净加速**（合计含 SmoothQuant 乘、行量化、int8 GEMM 三个 kernel）：

| 形状 (N×K) | M=64 | 192 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|
| k/v 0.5B (128×896) | 0.90× | 0.85× | 0.83× | 0.74× | 0.61× |
| q 0.5B (896×896) | 0.83× | 0.82× | 1.36× | 1.45× | 1.65× |
| gate 0.5B (4864×896) | 1.41× | 1.91× | 2.34× | 2.51× | 2.45× |
| k/v 7B (512×3584) | 0.57× | 0.98× | 1.08× | 1.22× | 1.01× |
| k/v 8B (1024×4096) | 1.12× | 1.59× | 1.67× | 1.77× | 1.52× |
| k/v 70B (1024×8192) | 0.82× | 1.57× | 1.67× | 1.48× | 1.39× |

- **M 不是决定因素**：0.5B 的 k/v 从 M=64 到 M=2048 一直是 0.6–0.9×，翻不过 1；
  M 只把 q 从 0.8 抬到 1.65、把 7B 的 k/v 从 0.57 抬到 1.22。大 M 还会把逐元素开销也放大：
  70B 的 k/v 在 M=2048 时平滑+量化 0.38 ms 已超过 GEMM 的 0.32 ms，净加速（1.48×）反低于 M=512（1.67×）。
- **决定因素是 N（输出宽度）**：k/v 的 N 在 0.5B 是 2×64=128，7B 是 512，8B/70B 是 1024。
  逐元素两次（SmoothQuant 乘 + 行量化）的开销 ∝ M×K，GEMM ∝ M×N×K，**比值 ∝ 1/N**；
  N=128 时 1.2–1.35× 的 GEMM 提速抵不过这两次开销。
- 换小块（`tile_sweep`：BM=32/16、BN=64）能让 0.5B k/v 的 GEMM 从 0.0166 降到 0.0112 ms
  （M=192），但仍不如 fp16 cuBLAS（0.0142 ms），加上两次逐元素还是 0.9× 以下 —— 不是 tiling 能救的。
- 对真正在部署的 0.5B：k/v 留 fp16 是对的选择（N=128 天生不适合 W8A8）；对大模型（7B 以上）
  k/v 也能赚 1.1–1.8×，但它在层内 GEMM 的 FLOP 占比很小（7B 的 k+v 只占 ~1.5%）。

> 诚实边界：M=192 这一列的小形状计时噪声大（q 在两次测量里是 1.20× 与 0.82×，
> 单次 kernel 只有 15 µs），M≥512 的几行才稳定；结论主要靠"0.5B k/v 在所有 M 上都亏"
> 与"N=512 以上在 M≥512 转正"这两条跨列的模式。

"""

if "#### 形状扫描：k/v 为什么亏" not in text:
    assert ANCHOR in text, "anchor not found"
    text = text.replace(ANCHOR, SEC + ANCHOR, 1)

ROW = "| `_p98_int8_real_shapes.py` | 142 | 真实形状的量化 GEMM 提速（CUDA Graph 回放，§0.11 更正表） |"
NEW = "| `_p100_int8_scaling.py` | 181 | M 64–2048 × 六种 N/K 的 int8 净加速 + 小块 tile_sweep（§0.11 形状扫描） |"
if "| `_p100_int8_scaling.py` |" not in text:
    assert ROW in text, "index row not found"
    text = text.replace(ROW, ROW + "\n" + NEW, 1)

README.write_text(text, encoding="utf-8")
print("README lines:", len(text.splitlines()), "| inserted:", "#### 形状扫描" in text)
