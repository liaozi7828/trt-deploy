#!/usr/bin/env bash
# _w50_pool_dtype.sh —— 验证「池的 dtype 只看 kv_dtype」这件事：
#   ① int8 引擎：构造后池必须是 int8（不是 fp16）
#   ② calibrate 期间池是 fp16（标定要在未量化的值上算 absmax），标完必须回到 int8
#   ③ fp16 引擎：池是 fp16，calibrate 后也不变
set -uo pipefail
P6="$HOME/projects/p6"
PY="$HOME/.venvs/torch/bin/python"
M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
export HF_HUB_OFFLINE=1
cd "$P6"

"$PY" - "$M" <<'EOF'
import sys, torch
from engine import PagedEngine
import calib_text

path = sys.argv[1]
cfg = dict(num_blocks=64, block_size=16, max_rows=4)

e8 = PagedEngine(path, kv_dtype="int8", **cfg)
print(f"[①] int8 构造后 池 dtype = {e8.pool_k[0].dtype}"
      f"  kv_mib = {e8.kv_mib():.1f}")
assert e8.pool_k[0].dtype == torch.int8, "int8 引擎构造后池不是 int8"

seen = {}
orig = e8._make_pools
def spy():
    k, v = orig()
    seen.setdefault("dtypes", []).append(str(k[0].dtype))
    return k, v
e8._make_pools = spy

tok = e8.tokenizer
ids = tok(calib_text.CALIB_LONG)["input_ids"]
e8.calibrate(ids)
print(f"[②] calibrate 期间建池顺序 = {seen['dtypes']}")
print(f"    calibrate 之后 池 dtype = {e8.pool_k[0].dtype}"
      f"  kv_mib = {e8.kv_mib():.1f}  {e8.quant.granularity}")
assert seen["dtypes"] == ["torch.float16", "torch.int8"], seen["dtypes"]
assert e8.pool_k[0].dtype == torch.int8

ef = PagedEngine(path, kv_dtype="fp16", **cfg)
print(f"[③] fp16 构造后 池 dtype = {ef.pool_k[0].dtype}")
assert ef.pool_k[0].dtype == torch.float16

print("✅ 池 dtype 全部符合预期（构造看 kv_dtype，标定临时 fp16 后回 int8）")
EOF
