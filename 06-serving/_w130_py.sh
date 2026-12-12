#!/usr/bin/env bash
# 跑 pyright（workspace p6），把结果落到 /tmp/py6.json，再打印汇总
#
# 版本：1.1.414 —— 与 VSCode 里 Pylance 自带的 pyright 同档。1.1.390 看不见
#   `reportOptionalMemberAccess`（`ok = (x.bias is not None and …)` 之后再用
#   x.bias）和 `reportPrivateImportUsage`（`torch._scaled_mm` / `torch._int_mm`），
#   所以用它验收会出现"命令行 0 错、VSCode 满屏红"。
#
# pyrightconfig.json 里关掉的三条：
#   reportUnusedExpression  —— 测时钟的预热循环 `a @ b`（值本来就该丢）
#   reportInvalidTypeForm   —— triton 的 `tl.constexpr` / `num_warps=`
#   reportPrivateImportUsage—— `torch._scaled_mm` / `torch._int_mm`（fp8/int8 唯一通路）
set -uo pipefail
WC="/mnt/c/Users/何俊杰/Documents/deepseek-harness/default-workspace/p6"
cd "$WC" || exit 1
export npm_config_registry=https://registry.npmmirror.com
npx --yes pyright@1.1.414 --pythonpath "$HOME/.venvs/torch/bin/python" --outputjson > /tmp/py6.json 2>/dev/null
"$HOME/.venvs/torch/bin/python" "$WC/_w128_group.py"
echo
"$HOME/.venvs/torch/bin/python" "$WC/_w128_warn.py"
