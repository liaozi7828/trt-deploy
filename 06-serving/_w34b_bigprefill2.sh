#!/usr/bin/env bash
# _w34b_bigprefill2.sh —— 与 _w34 同样的 2×2，但把负载调成"排队不主导"的量级，
# 让 TTFT / ITL 变成可解释的数（_w34 用了 96 条 × 1024 token 的突发，TTFT 全是排队）。
#
#   A  chunk=2048 continuous
#   B  chunk=2048 wave
#   C  chunk=512  continuous
#   D  chunk=128  continuous
#
# 负载：48 条同时到达、prompt 中位 512（σ0.1）、输出 8..128（中位 32）、max_running 16。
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

run_one() {
  local tag="$1" chunk="$2" admit="$3"
  local out row
  out=$("$PY" run_bench.py "${COMMON[@]}" --max-prefill-tokens "$chunk" \
        --admit-mode "$admit" 2>&1 | grep -v "Loading weights")
  row=$(echo "$out" | grep -E '^ *0\.0 ' | head -1)
  if [ -z "$row" ]; then
    echo "  [$tag] 没拿到数据行："; echo "$out" | tail -8; return 1
  fi
  echo "$row" | awk -v t="$tag" -v c="$chunk" -v a="$admit" \
    '{printf "  %-2s chunk=%-5s %-11s tok/s=%-8s TTFTp50=%-8s TTFTp99=%-8s ITLp50=%-7s E2Ep99=%-9s 完成=%s\n", t, c, a, $5, $6, $7, $8, $9, $4}'
}

echo "============================================================"
echo " 48 条同时到达 · prompt 512 · 输出 8..128 · graph 开"
echo "============================================================"
run_one A 2048 continuous
run_one B 2048 wave
run_one C 512  continuous
run_one D 128  continuous
