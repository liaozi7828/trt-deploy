#!/usr/bin/env bash
# 第 7 步：前缀缓存为什么在这台机器上"更慢"？逐条看 TTFT 分布
set -u
cd "$HOME/projects/p6" || exit 1
PY="$HOME/.venvs/torch/bin/python"
M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"

for mode in on off; do
  extra=""
  [ "$mode" = "off" ] && extra="--no-prefix-cache"
  echo "########## prefix cache $mode ##########"
  "$PY" run_bench.py --engine real --model "$M" --graph --qps 4 --requests 12 \
    --shared-prefix 512 --num-blocks 2048 --max-running 16 $extra \
    --out "/tmp/pc_${mode}.json" 2>&1 | tail -6
done

echo
echo "########## 逐条 TTFT（ms）与 prompt 长度 ##########"
"$PY" - <<'PY'
import json
for mode in ("on", "off"):
    rows = json.load(open(f"/tmp/pc_{mode}.json"))
    if isinstance(rows, dict):
        rows = rows.get("requests") or rows.get("rows") or []
    xs = [(r.get("prompt_len", r.get("n_prompt", -1)), r.get("ttft_ms", -1)) for r in rows]
    print(f"--- {mode} ---")
    print("  ".join(f"{p}:{t:.0f}" for p, t in xs))
PY
