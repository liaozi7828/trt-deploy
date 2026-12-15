"""把「k/v 留 fp16」这一档写进 06-serving/README.md 的 §0.11（幂等）。"""
from __future__ import annotations

import sys
from pathlib import Path

PATH = Path.home() / "projects" / "repo" / "06-serving" / "README.md"

NEW_SECTION = """#### 照形状扫描的结论改配置：k/v 留 fp16，精度回到 96.9%（`_p100` → `_p114`）

`_p100` 的结论是 0.5B 的 k/v（N=128）W8A8 净亏，于是把量化列表从 q/k/v/gate/up 收缩成
**q/gate/up**：`enable_int8(keep=("o_proj","down_proj","k_proj","v_proj"), head=False)`，
72 个 Linear 换掉了（原来是 120 个）。同一确定性口径（64 行 ctx 320，fp16 两遍 rel = 0）：

| 配置 | int8 的 Linear | rel | top-1 |
|---|---|---|---|
| 留 o/down + head fp16（上面那张表） | 120 | 0.0401 | 90.6% |
| **留 o/down/k/v + head fp16（现采纳）** | 72 | **0.0346** | **96.9%** |

（192 行那一档：rel 0.0380 → 0.0373，top-1 都是 93.2%。）

一步没有损失（`_p80_decode_ab.py`，同进程、同一张图，新配置）：

| 行数 | fp16 | int8 | int8/fp16 |
|---|---|---|---|
| 128 | 12.038 ms | 10.704 ms | 0.889 |
| 192 | 16.709 | 14.692 | 0.879 |
| 256 | 22.616 | 19.675 | 0.870 |

端到端重新配对（`_p114_int8_e2e_pair.py`：两台引擎**都先建好**，再交替跑两轮）：

| 轮 | 先跑的臂 | fp16 | int8 | int8/fp16 |
|---|---|---|---|---|
| 0 | fp16 | 10728.8 tok/s（一步 10.78 ms） | 12413.5（10.13） | **1.157×** |
| 1 | int8 | 10487.5（11.44） | 12646.2（9.65） | **1.206×** |

两轮方向一致（归一化 1.229 / 1.220）。之前 `_p75 --mode e2e` 的 0.970× 与 1.417× 是
"建一台、跑一台、再建另一台"测的，两次之间隔着约 6 分钟的 int8 编译，时钟早跑偏了；
`_p114` 把编译放在最前面一次做完、两臂交替，这才是可比的端到端口径。

"""


def main() -> int:
    text = PATH.read_text(encoding="utf-8")
    orig_len = len(text)

    if "#### 照形状扫描的结论改配置" not in text:
        anchor = "#### 一步真的快了（`_p80_decode_ab.py`，同进程、同一张图、交替）\n"
        if anchor not in text:
            print("缺少锚点：一步真的快了")
            return 1
        text = text.replace(anchor, NEW_SECTION + anchor, 1)
        print("插入新小节")

    old_title = "### 0.11 把 GEMM 压成 int8：精度救回来了，端到端没赚到（`_p65`–`_p81`）"
    new_title = "### 0.11 把 GEMM 压成 int8：精度救回来了，端到端也赚到了（`_p65`–`_p114`）"
    if old_title in text:
        text = text.replace(old_title, new_title, 1)
        print("更新标题")

    old_intro = ("fp8 没做到的那件事（精度可用），但没做到另一件（端到端更快）。\n")
    new_intro = ("fp8 没做到的那件事（精度可用）；端到端一开始因测量口径被判成\"没赚到\"，\n"
                 "把两台引擎都先建好再交替配对之后，结论是快 **16–21%**（见 `_p114` 那节）。\n")
    if old_intro in text:
        text = text.replace(old_intro, new_intro, 1)
        print("更新引言")

    old_row = "| **留 o/down + head（采用这一档）** | 120 | **0.0401** | **90.6%** |"
    new_row = ("| 留 o/down + head | 120 | 0.0401 | 90.6% |\n"
               "| **留 o/down/k/v + head（现采纳）** | 72 | **0.0346** | **96.9%** |")
    if old_row in text:
        text = text.replace(old_row, new_row, 1)
        print("更新精度表")

    old_h = "#### 一步真的快了（`_p80_decode_ab.py`，同进程、同一张图、交替）"
    new_h = "#### 一步真的快了（`_p80_decode_ab.py`，同进程、同一张图、交替；旧配置 = 留 o/down + head fp16）"
    if old_h in text:
        text = text.replace(old_h, new_h, 1)
        print("更新一步标题")

    old_e2e_h = "#### 端到端：在噪声里，没有赚到（`_p75_int8_e2e.py`，192 并发，prompt 256 共享 192，输出 128）"
    new_e2e_h = ("#### 端到端（旧口径：建一台跑一台）：在噪声里，没有赚到（`_p75_int8_e2e.py`，192 并发，"
                 "prompt 256 共享 192，输出 128）")
    if old_e2e_h in text:
        text = text.replace(old_e2e_h, new_e2e_h, 1)
        print("更新端到端标题")

    old_note = ("所以只能下这个结论：**端到端在 ±4% 的噪声内，中位约 1.01×**；而 decode 一步的 −15% 是确定的。\n")
    new_note = ("所以只能下这个结论：**端到端在 ±4% 的噪声内，中位约 1.01×**；而 decode 一步的 −15% 是确定的。\n\n"
                "> 这是**旧配置（留 o/down + head fp16）+ 旧口径**的结论。`_p114_int8_e2e_pair.py` 用"
                "\"两台引擎先都建好、再交替两轮\"重做（新配置：留 o/down/k/v + head fp16），"
                "给的是 **1.157× / 1.206×**，见上面 `_p114` 那节。\n")
    if old_note in text and "`_p114_int8_e2e_pair.py` 用" not in text:
        text = text.replace(old_note, new_note, 1)
        print("更新端到端结论")

    old_c1 = ("1. **\"更靠谱\"做到了**：同样是 8 位，fp8 是 1.6% top-1，int8 W8A8（逐 token + 平滑 + 留 head/down）\n"
              "   是 **90.6%**。GEMM 本来就贴着 fp16 峰值，要再压只有低位宽这一条路，而它在 0.5B 上仍要付出\n"
              "   **约 9.4% 的下一 token 偏差**。\n")
    new_c1 = ("1. **\"更靠谱\"做到了**：同样是 8 位，fp8 是 1.6% top-1，int8 W8A8（逐 token + 平滑 + 留 head/down）\n"
              "   是 **90.6%**；再把 k/v 也留 fp16（72 个 Linear）之后是 **96.9%**。GEMM 本来就贴着 fp16 峰值，\n"
              "   要再压只有低位宽这一条路。\n")
    if old_c1 in text:
        text = text.replace(old_c1, new_c1, 1)
        print("更新结论 1")

    old_c2 = ("2. **\"算力瓶颈\"没有真正解开**：单个 GEMM 快 1.25–2.79 倍、一步快 13–19%，端到端则**取决于 decode\n"
              "   占多大比例** —— 192 并发 0.97–1.07×（噪声内），512 并发 1.19×。原因是 step 里 GEMM 只占 27%，\n"
              "   且 int8 要为小矩阵付量化开销（o_proj 0.45×）；加并发只能让 decode 的占比变大，不能提高那个 27%。\n")
    new_c2 = ("2. **\"算力瓶颈\"没有真正解开**：单个 GEMM 快 1.25–2.79 倍、一步快 11–19%，端到端配对 **1.16–1.21×**\n"
              "   （`_p114`，192 并发，两台引擎驻留交替）；更早的端到端因\"建一台跑一台\"的噪声被判成\"没赚到\"。\n"
              "   原因是 step 里 GEMM 只占 27%，加并发只能让 decode 的占比变大，不能提高那个 27%。\n")
    if old_c2 in text:
        text = text.replace(old_c2, new_c2, 1)
        print("更新结论 2")

    old_c3 = ("3. 所以**没进默认路径**：`enable_int8()` 留着（`enable_int8(keep=(\"o_proj\",\"down_proj\"), head=False)`\n"
              "   是这个模型上\"精度可用\"的那一档），默认仍是 fp16。要走这条路，得先接受那 9.4% 的偏差，或者换\n"
              "   更细的分块 scale（`_p71`：分块能到 90.6%，但 kernel 慢 1.40×，等于白干）。\n")
    new_c3 = ("3. 所以**没进默认路径**：`enable_int8()` 留着（`enable_int8(keep=(\"o_proj\",\"down_proj\",\"k_proj\",\"v_proj\"), head=False)`\n"
              "   是现采纳的那一档，96.9% top-1），默认仍是 fp16。要走这条路，得接受那约 3% 的下一 token 偏差，\n"
              "   或者换更细的分块 scale（`_p71`：分块能到 90.6%，但 kernel 慢 1.40×，等于白干）。\n")
    if old_c3 in text:
        text = text.replace(old_c3, new_c3, 1)
        print("更新结论 3")

    old_cmd = ("$PY _p80_decode_ab.py   --model \"$M\" --rows 128,192,256    # 一步的同进程 A/B\n")
    new_cmd = ("$PY _p80_decode_ab.py   --model \"$M\" --rows 128,192,256    # 一步的同进程 A/B\n"
               "$PY _p80_decode_ab.py   --model \"$M\" --rows 128,192,256 --keep o_proj,down_proj,k_proj,v_proj\n"
               "$PY _p114_int8_e2e_pair.py --model \"$M\" --rounds 2         # 端到端配对（两台引擎驻留）\n")
    if old_cmd in text:
        text = text.replace(old_cmd, new_cmd, 1)
        print("更新命令块")

    # 文件索引
    old_idx = "| `_p80_decode_ab.py` | 74 | 同一张图、同进程交替：一步的 fp16 vs int8 |"
    new_idx = "| `_p80_decode_ab.py` | 81 | 同一张图、同进程交替：一步的 fp16 vs int8（`--keep`/`--head-int8`） |"
    if old_idx in text:
        text = text.replace(old_idx, new_idx, 1)
        print("更新索引 _p80")
    if "| `_p114_int8_e2e_pair.py` |" not in text:
        anchor = "| `_p80_decode_ab.py` | 81 |"
        idx = text.index(anchor)
        eol = text.index("\n", idx)
        row = "\n| `_p114_int8_e2e_pair.py` | 120 | 端到端配对：两台引擎驻留、交替两轮 |"
        text = text[:eol] + row + text[eol:]
        print("索引添加 _p114")

    if len(text) == orig_len:
        print("没有变化")
        return 0
    PATH.write_text(text, encoding="utf-8")
    print(f"写入 {PATH}（{len(text.splitlines())} 行）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
