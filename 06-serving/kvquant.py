"""kvquant.py —— KV 量化的配置、标定与显存账。

为什么把这个单独成一个文件：**显存账和精度账必须能分开算**。
"上 int8 KV 省了多少 MB" 是纯算术题（不依赖 GPU），
"掉了多少精度" 才需要显卡。前者放在这里而且有单测，
后者在 `_selftest_kernel.py` 里跑（需要 GPU）。

两个量化档位（都是对称量化，zero_point 恒为 0）：
  · fp16 KV：2 字节/元素，基线
  · int8 KV：1 字节/元素 + 每层每张量一个 fp32 scale（可忽略的固定开销）
    反量化在 kernel 里做（`paged_attn._paged_decode_q8`），不落回 fp16 显存。
"""

from __future__ import annotations

import math


def kv_bytes_per_token(n_layer: int, n_kv_heads: int, head_dim: int,
                       dtype_bytes: int = 2) -> int:
    """一条请求每多一个 token，KV 要多占多少字节。

    公式：`2(K和V) × n_layer × n_kv_heads × head_dim × dtype_bytes`

    Qwen2.5-0.5B（24 层、2 个 KV 头、64 维、fp16）算出来是 **12,288 B = 12 KB**。
    注意是 `n_kv_heads`（2）不是 `n_heads`（14）——GQA 让 KV 只有 query 头的 1/7。
    """
    if n_layer <= 0 or n_kv_heads <= 0 or head_dim <= 0:
        raise ValueError(
            f"层数/头数/维度都必须 > 0，收到 {n_layer}/{n_kv_heads}/{head_dim}")
    if dtype_bytes not in (1, 2, 4):
        raise ValueError(f"dtype_bytes 只支持 1/2/4，收到 {dtype_bytes}")
    return 2 * n_layer * n_kv_heads * head_dim * dtype_bytes


def pool_bytes(num_blocks: int, block_size: int, n_layer: int,
               n_kv_heads: int, head_dim: int, dtype_bytes: int = 2) -> int:
    """整块池的显存（预分配，一次到位）。"""
    return (num_blocks * kv_bytes_per_token(n_layer, n_kv_heads, head_dim,
                                            dtype_bytes) * block_size // 1) // 1


def max_blocks_for_budget(budget_bytes: int, block_size: int, n_layer: int,
                          n_kv_heads: int, head_dim: int,
                          dtype_bytes: int = 2) -> int:
    """给定 KV 预算能开多少块（用来反推 `--num-blocks`）。"""
    per_block = kv_bytes_per_token(n_layer, n_kv_heads, head_dim,
                                   dtype_bytes) * block_size
    return max(1, int(budget_bytes) // per_block)


def density_gain(dtype_bytes_from: int, dtype_bytes_to: int) -> float:
    """KV 显存能省几倍（2 → 1 就是 2.0×）。"""
    if dtype_bytes_to <= 0:
        raise ValueError("dtype_bytes_to 必须 > 0")
    return dtype_bytes_from / dtype_bytes_to


class KvQuantConfig:
    """量化参数 + 标定结果。

    标定策略：**跑一条真实 prompt，取该层 KV 的最大绝对值**。
    这是"在线标定"，优点是零额外成本，缺点是只看到一条样本的分布 ——
    所以必须报"截断率"（`clipped_ratio`），不为 0 就说明 scale 估小了。

    粒度：**K 和 V 都是每头每通道**（每层 `hkv × head_dim` 个 scale）。
    这本来被我设计成"K 细、V 粗"的不对称结构，理由是"V 没有离群通道"——
    **实测把这个假设否掉了**：同一批真实 KV 上，V 用 per-layer 的往返误差
    1.21–1.73%，改成 per-channel 立刻降到 0.40%（`_w18_iso.py` 会同时打印
    两个数）。既然 buy 得到、而且对称后 kernel 少一个特例，就都做细。

    为什么粒度这么重要：`scale = absmax/127`，只要某一维有离群值，
    该维的量化步长就被撑大，正常值只剩几个量化格。本项目 L8 的 |K|max = 223、
    典型值 ~10 —— per-layer 标量时步长 1.75，attention 输出误差 17%，
    整句生成退化成「。。。。」；per-channel 后降到 1% 量级。

    `calibrate()` 只接受 `list[list[float]]`（每层一个 `hkv*head_dim` 长度
    的列表）。粗粒度的实现已被删除，而不是留一个开关 —— 留开关的结果是
    某天有人顺手打开它，然后拿到一份"能跑但答案不对"的引擎。
    """

    def __init__(self, dtype: str = "fp16", scale_floor: float = 1e-6) -> None:
        if dtype not in ("fp16", "int8"):
            raise ValueError(f"dtype 只支持 fp16/int8，收到 {dtype!r}")
        self.dtype = dtype
        self.scale_floor = scale_floor
        self.k_scale: list[list[float]] = []
        self.v_scale: list[list[float]] = []
        self.channels = 0                # 每层多少个 scale（hkv*head_dim）
        self.margin = 1.0
        self.clipped_ratio = 0.0
        self.calibrated = False

    @property
    def dtype_bytes(self) -> int:
        return 1 if self.dtype == "int8" else 2

    @property
    def granularity(self) -> str:
        return "fp16" if self.dtype != "int8" else f"k/v 都是 per-channel({self.channels})"

    def calibrate(self, k_absmax, v_absmax, clipped_ratio: float = 0.0,
                  margin: float = 1.0) -> None:
        if margin < 1.0:
            raise ValueError(f"margin 必须 ≥ 1.0（收到 {margin}）：小于 1 会让 scale 更小、截断更多")
        if len(k_absmax) != len(v_absmax):
            raise ValueError(
                f"k/v 的层数不一致：{len(k_absmax)} vs {len(v_absmax)}")
        if not k_absmax:
            raise ValueError("标定数据为空：至少要有一层")
        for name, arr in (("k_absmax", k_absmax), ("v_absmax", v_absmax)):
            bad = [i for i, x in enumerate(arr) if not isinstance(x, (list, tuple))]
            if bad:
                raise ValueError(
                    f"{name} 必须是每层一个列表（per-channel），第 {bad[:3]} 层收到标量；"
                    "粗粒度已移除")
            widths = {len(x) for x in arr}
            if len(widths) != 1:
                raise ValueError(f"{name} 各层的通道数不一致：{sorted(widths)}")
        if len({len(x) for x in k_absmax}) != len({len(x) for x in v_absmax}):
            raise ValueError("k/v 的通道数不一致")
        self.channels = len(k_absmax[0])
        self.margin = float(margin)
        # /127 而不是 /128：int8 对称量化的范围是 [-127, 127]
        self.k_scale = [[max(float(m) * margin / 127.0, self.scale_floor)
                         for m in row] for row in k_absmax]
        self.v_scale = [[max(float(m) * margin / 127.0, self.scale_floor)
                         for m in row] for row in v_absmax]
        self.clipped_ratio = float(clipped_ratio)
        self.calibrated = True

    def k_scale_flat(self, layer: int) -> list[float]:
        """某一层的 K scale，摊平成一维列表（长度 = hkv*head_dim）。"""
        if not 0 <= layer < len(self.k_scale):
            raise IndexError(f"层号 {layer} 越界（共 {len(self.k_scale)} 层）")
        return [float(x) for x in self.k_scale[layer]]

    def v_scale_flat(self, layer: int) -> list[float]:
        """某一层的 V scale，摊平成一维列表（长度 = hkv*head_dim）。"""
        if not 0 <= layer < len(self.v_scale):
            raise IndexError(f"层号 {layer} 越界（共 {len(self.v_scale)} 层）")
        return [float(x) for x in self.v_scale[layer]]

    def describe(self, n_layer: int, n_kv_heads: int, head_dim: int) -> str:
        base = kv_bytes_per_token(n_layer, n_kv_heads, head_dim, 2)
        cur = kv_bytes_per_token(n_layer, n_kv_heads, head_dim, self.dtype_bytes)
        s = (f"KV 量化 {self.dtype}：{cur} B/token "
             f"（fp16 是 {base} B，省 {density_gain(2, self.dtype_bytes):.2f}×）")
        if self.dtype == "int8":
            if not self.calibrated:
                s += " · ⚠️ 未标定"
            else:
                flat: list[float] = []
                for i in range(len(self.k_scale)):
                    flat.extend(self.k_scale_flat(i))
                s += (f" · 粒度 {self.granularity} · k_scale 中位 "
                      f"{_median(flat):.3e} · 截断率 "
                      f"{self.clipped_ratio * 100:.4f}%")
                if self.margin != 1.0:
                    s += f" · 安全系数 ×{self.margin:g}"
                if self.clipped_ratio > 1e-4:
                    s += " ⚠️ 截断率偏高，scale 可能估小了（掉点会很明显）"
        return s


def _median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else 0.5 * (s[mid - 1] + s[mid])


def expect_kv_mib(num_blocks: int, block_size: int, n_layer: int,
                  n_kv_heads: int, head_dim: int, dtype_bytes: int = 2) -> float:
    """给 README/日志用：整池多少 MiB。"""
    return pool_bytes(num_blocks, block_size, n_layer, n_kv_heads,
                      head_dim, dtype_bytes) / (1024 ** 2)


def tokens_capacity(num_blocks: int, block_size: int) -> int:
    """池子最多装多少 token（单行用满时）。"""
    return num_blocks * block_size


def check_int8_supported() -> tuple[bool, str]:
    """int8 KV 的前提：kernel 必须支持 int8 池。纯 Python 侧只做能力声明。"""
    try:
        import paged_attn
    except Exception as exc:                              # noqa: BLE001
        return False, f"导入 paged_attn 失败：{type(exc).__name__}: {exc}"
    if not getattr(paged_attn, "HAVE_TRITON", False):
        return False, "没有 triton，int8 池无法反量化（kernel 路径需要它）"
    if not hasattr(paged_attn, "_decode_q8") and not hasattr(
            paged_attn, "quantize_kv"):
        return False, "paged_attn 里没有 int8 相关实现"
    return True, "ok"


if __name__ == "__main__":                                # pragma: no cover
    print("Qwen2.5-0.5B 的 KV 账：")
    for dt, nb in (("fp16", 2), ("int8", 1)):
        b = kv_bytes_per_token(24, 2, 64, nb)
        print(f"  {dt}: {b} B/token；2048 块×16 = {expect_kv_mib(2048, 16, 24, 2, 64, nb):.1f} MiB")
    print(f"  int8 省 {density_gain(2, 1):.1f}×")
    print(f"  1 GiB 预算 → {max_blocks_for_budget(1 << 30, 16, 24, 2, 64, 1)} 块（int8）")
    assert math.isfinite(expect_kv_mib(1, 16, 24, 2, 64, 2))
