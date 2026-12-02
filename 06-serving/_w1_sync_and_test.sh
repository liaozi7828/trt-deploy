#!/usr/bin/env bash
# 第 1 步：同步 + 纯 Python 自检 + 环境体检
set -u
WC=$(ls -d /mnt/c/Users/*/Documents/deepseek-harness/default-workspace | head -1)
echo "WC=$WC"
mkdir -p "$HOME/projects/p6"
cp -r "$WC/p6/." "$HOME/projects/p6/"
cd "$HOME/projects/p6" || exit 1
rm -rf __pycache__

PY="$HOME/.venvs/torch/bin/python"
echo "--- 环境 ---"
"$PY" -V
"$PY" - <<'EOF'
import torch, sys
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("gpu", p.name, p.multi_processor_count, "SM", round(p.total_memory/2**30, 2), "GB")
try:
    import triton
    print("triton", triton.__version__)
except Exception as e:
    print("triton MISSING:", e)
try:
    import fastapi, uvicorn, httpx
    print("fastapi", fastapi.__version__, "uvicorn", uvicorn.__version__, "httpx", httpx.__version__)
except Exception as e:
    print("web deps MISSING:", e)
EOF

M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
if [ -f "$M/config.json" ]; then echo "model OK  $M"; else echo "model MISSING  $M"; fi

echo "--- _selftest.py ---"
"$PY" _selftest.py 2>&1 | tail -6
echo "--- _selftest_runtime.py ---"
"$PY" _selftest_runtime.py 2>&1 | tail -6
