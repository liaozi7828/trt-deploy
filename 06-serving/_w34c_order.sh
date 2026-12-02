#!/usr/bin/env bash
# _w34c_order.sh —— 同一组 2×2 跑两轮、顺序相反，用来判断组间差异是"配置"还是"跑的顺序"。
#
# 上一版（_w34b）出现了一个反直觉结果：chunk=512 比 chunk=2048 快 1.6×。
# 两种可能：①大块 prefill 真更慢（那就得改结论）；②组间差异来自运行顺序/机器状态
# （前面在 p5 上实测过同一份 engine 跨运行差 31–43%）。
# 判据：同一配置两轮之间差多少；若"轮次"的影响和"配置"的影响同量级，就不能下结论。
#
# 同时打印：preemptions（抢占 = 池子不够导致重算）、steps、decode_calls。
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
bash "$HERE/_w0_cp.sh" || exit 1
cd "$HOME/projects/p6" || exit 1

PY=~/.venvs/torch/bin/python
M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"

COMMON=(--engine real --model "$M" --graph --qps 0 --requests 48
        --prompt-median 512 --prompt-sigma 0.1 --prompt-min 384 --prompt-max 640
        --output-median 32 --output-sigma 0.5 --output-min 8 --output-max 128
        --num-blocks 2048 --max-running 16 --max-model-len 2048)

one() {  # $1=tag $2=chunk $3=admit $4=round
  local tag="$1"
  local chunk="$2"
  local admit="$3"
  local rnd="$4"
  local out="/tmp/w34_${tag}_${rnd}.json"
  "$PY" run_bench.py "${COMMON[@]}" --max-prefill-tokens "$chunk" \
        --admit-mode "$admit" --out "$out" >/dev/null 2>&1
  "$PY" - "$out" "$tag" "$chunk" "$admit" "$rnd" <<'PY'
import json, sys
path, tag, chunk, admit, rnd = sys.argv[1:6]
d = json.load(open(path))
r = d["rows"][0]
print(f"  r{rnd} {tag} chunk={chunk:<5} {admit:<11} "
      f"tok/s={r['tok_s']:<8} wall={r['wall_s']:<8} steps={r['steps']:<6} "
      f"抢占={r['preemptions']:<4} TTFTp50={r['ttft_p50']:<9} ITLp50={r['itl_p50']}")
PY
}

echo "第一轮 A C D B"
one A 2048 continuous 1
one C 512  continuous 1
one D 128  continuous 1
one B 2048 wave       1

echo "第二轮 B D C A（顺序相反）"
one B 2048 wave       2
one D 128  continuous 2
one C 512  continuous 2
one A 2048 continuous 2
