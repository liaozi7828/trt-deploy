#!/usr/bin/env bash
# _w34_bigprefill.sh —— prefill 块大小 / 准入模式 的 2×2，用来回答一个问题：
#   "两个优化在 p5 里测不出收益，是不是因为我用了 68 token 的小块？"
#
# 设计（每组只差一个变量，其余完全一样，全部同进程参数、同一台机器顺序跑）：
#   A  chunk=2048, continuous   ← 大块，固定开销摊到 1024 token 上
#   B  chunk=2048, wave         ← 同块大小，关掉 continuous batching
#   C  chunk=512,  continuous   ← 中等块
#   D  chunk=128,  continuous   ← 小块，固定开销占主导（复现 p5 的情形）
#
# 负载：96 条、全部同时到达（--qps 0）、prompt 中位 1024（σ0.1）、输出 8..256（高方差，
# 这样 continuous batching 才有"长短不齐"可补），max_running 16，graph 打开。
#
# 判据（写死在脚本末尾）：
#   ① 大块下 A/B 的差距 > 小块下 A/D 的差距 → 说明"块小导致测不出收益"成立
#   ② C/D 明显慢于 A → 说明 chunked prefill 的真代价来自调用次数而不是 token 数
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
bash "$HERE/_w0_cp.sh" || exit 1
cd "$HOME/projects/p6" || exit 1

PY=~/.venvs/torch/bin/python
M="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
[ -d "$M" ] || { echo "模型目录不存在: $M"; exit 1; }

COMMON=(--engine real --model "$M" --graph --qps 0 --requests 96
        --prompt-median 1024 --prompt-sigma 0.1 --prompt-min 512 --prompt-max 2048
        --output-median 16 --output-sigma 0.9 --output-min 8 --output-max 256
        --num-blocks 2048 --max-running 16 --max-model-len 2048)

run_one() {  # $1=tag $2=chunk $3=admit
  local tag="$1" chunk="$2" admit="$3"
  local out
  out=$("$PY" run_bench.py "${COMMON[@]}" --max-prefill-tokens "$chunk" \
        --admit-mode "$admit" 2>&1 | grep -v "Loading weights")
  local row
  row=$(echo "$out" | grep -E '^ *0\.0 ' | head -1)
  if [ -z "$row" ]; then
    echo "  [$tag] 没拿到数据行，原始输出尾部："
    echo "$out" | tail -8
    return 1
  fi
  # 行格式: qps requests rejected done tok_s ttftp50 ttftp99 itlp50 e2ep99 preempt hit
  echo "$row" | awk -v t="$tag" -v c="$chunk" -v a="$admit" \
    '{printf "  %-4s chunk=%-5s %-11s tok/s=%-8s TTFTp50=%-8s TTFTp99=%-8s ITLp50=%-7s E2Ep99=%-9s 完成=%s\n", t, c, a, $5, $6, $7, $8, $9, $4}'
  echo "$row" | awk '{print $5}' >> /tmp/_w34_toks.txt
}

echo "============================================================"
echo " prefill 块大小 × 准入模式（96 条同时到达，prompt 1024，graph 开）"
echo "============================================================"
: > /tmp/_w34_toks.txt
run_one A 2048 continuous
run_one B 2048 wave
run_one C 512  continuous
run_one D 128  continuous

echo
echo "提示：tok/s 的绝对值和机器状态有关，只做本组内的相对比较。"
echo "要看的是 A vs B（同块大小、只差准入）与 A vs D（只差块大小）。"
