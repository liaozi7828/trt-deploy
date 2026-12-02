"""_w23_check.py —— 交付前的语法/接线自检（不碰 GPU，Windows 上也能跑）。

为什么需要它：`py_compile` 只查语法，查不出"某个分支根本进不去"。这里除了编译，
还断言几条关键接线存在（每条都对应一次真实踩过的坑）：
  ① server 有 --engine fake 分支    —— 容器/CI 里无 GPU 也能验 HTTP
  ② --model 不再是无条件 required   —— 否则 fake 模式起不来
  ③ FakeEngine 带 tokenizer         —— server 的 warmup/decode 都调它
  ④ gather_sdpa 里有 causal mask    —— 漏了它 prefill 会偷看未来（85% 误差）
  ⑤ _w18/_w15/_w17 用 CALIB_LONG    —— 短标定会让 per-channel 低估 13%
  ⑥ server 默认 --calib-prompt 是 CALIB_LONG
"""

from __future__ import annotations

import py_compile
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAILS: list[str] = []

# Windows 控制台默认是 GBK，打 ✅/❌ 会 UnicodeEncodeError。这里强制 UTF-8 输出，
# 终端里可能显示成乱码，但至少不会崩（WSL 里本来就正常）。
# 判 isinstance 而不是 hasattr：`reconfigure` 只在 TextIOWrapper 上有，类型检查器
# 也认这个分支（`getattr`/`hasattr` 不会收窄类型）。
if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def check(cond: bool, what: str) -> None:
    print(f"  {'✅' if cond else '❌'} {what}")
    if not cond:
        FAILS.append(what)


def main() -> int:
    pys = sorted(HERE.glob("*.py"))
    bad = []
    for p in pys:
        try:
            py_compile.compile(str(p), doraise=True)
        except Exception as exc:                        # noqa: BLE001
            bad.append(f"{p.name}: {exc}")
    print(f"=== 1. 编译 {len(pys)} 个 .py ===")
    check(not bad, "全部编译通过" if not bad else f"编译失败 {bad}")

    print("=== 2. 关键接线 ===")
    srv = (HERE / "server.py").read_text(encoding="utf-8")
    rb = (HERE / "run_bench.py").read_text(encoding="utf-8")
    pa = (HERE / "paged_attn.py").read_text(encoding="utf-8")

    check('args.engine == "fake"' in srv, "server 有 --engine fake 分支")
    check('ap.add_argument("--model", default=None' in srv, "--model 在 fake 模式下可省")
    check("--engine real 时必须给 --model" in srv, "real 模式下缺 --model 会报错")
    check("self.tokenizer = FakeTokenizer()" in rb, "FakeEngine 带 tokenizer")
    check("def __call__" in rb and "def decode" in rb, "FakeTokenizer 有 __call__/decode")
    # 判"有没有定义"，不判"有没有提到"——文档里写着"故意不提供"也会命中裸子串。
    fake_tok = rb.split("class FakeTokenizer")[1].split("class FakeEngine")[0]
    check("def apply_chat_template" not in fake_tok,
          "FakeTokenizer 故意不实现 apply_chat_template（逼 server 走退化分支）")
    check("keep = (kpos <= qpos.view(rows, qlen, 1))" in pa, "gather_sdpa 有 causal mask")
    check("raise ValueError" in pa.split("def gather_sdpa")[1][:2000], "prefill chunk 长度错会报错")

    print("=== 3. 标定样本接线 ===")
    for name in ("_w18_iso.py", "_w15_int8.py", "_w17_logits.py"):
        src = (HERE / name).read_text(encoding="utf-8")
        check("CALIB = CALIB_LONG" in src and "from calib_text import CALIB_LONG" in src,
              f"{name} 用 CALIB_LONG")
    check("default=calib_text.CALIB_LONG" in srv, "server --calib-prompt 默认长样本")

    print("=== 4. calib_text 自洽 ===")
    import calib_text as C
    check(len(C.CALIB_SHORT) > 0 and len(C.CALIB_LONG) > len(C.CALIB_SHORT),
          "CALIB_LONG 比 CALIB_SHORT 长")
    check(C.MIN_TOKENS_HINT == 64, "MIN_TOKENS_HINT == 64")

    print()
    if FAILS:
        print(f"❌ {len(FAILS)} 项未过")
        return 1
    print("✅ 全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
