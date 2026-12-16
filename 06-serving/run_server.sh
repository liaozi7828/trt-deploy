#!/usr/bin/env bash
# 一条命令起服务（无 Docker 的路径）。在 p6/ 下执行：
#
#   bash run_server.sh
#   MODEL=~/models/Qwen2.5-0.5B-Instruct bash run_server.sh
#   MAX_RUNNING=16 NUM_BLOCKS=2048 bash run_server.sh      # 小机器 / 省显存
#   GRAPH=0 KV_DTYPE=int8 bash run_server.sh
#   INT8_WEIGHTS=0 COMPILE=0 bash run_server.sh           # 关掉 int8 权重 / compile(decode)
#
# 只做四件事：找解释器 → 找模型目录 → 检查依赖 → 起 server.py。
# 不装依赖（那是 requirements-serving.txt 的事，别把两件事混在一个脚本里）。
set -euo pipefail

PY="${PY:-$HOME/.venvs/torch/bin/python}"
PORT="${PORT:-8000}"
# 默认容量：512 行 + 16384 块（ctx 512 时 512 条刚好装下，KV 池约 3 GiB）。
# 想低延迟就显式压到 192 行（TTFT 0.87 s 对 1.5 s；修掉前缀假命中后吞吐 9587 对 10047 tok/s）：
#   MAX_RUNNING=192 NUM_BLOCKS=8192 bash run_server.sh
NUM_BLOCKS="${NUM_BLOCKS:-16384}"
BLOCK_SIZE="${BLOCK_SIZE:-16}"
MAX_RUNNING="${MAX_RUNNING:-512}"
KV_DTYPE="${KV_DTYPE:-fp16}"
GRAPH="${GRAPH:-1}"
# 最优版默认：int8 W8A8 权重（q/gate/up，k/v/o/down 与 head 留 fp16）+
# decode 的 torch.compile + 宽图尺寸。哪一项不想要就把它设 0。
INT8_WEIGHTS="${INT8_WEIGHTS:-1}"
INT8_KEEP="${INT8_KEEP:-o_proj,down_proj,k_proj,v_proj}"
INT8_ALPHA="${INT8_ALPHA:-0.5}"
COMPILE="${COMPILE:-1}"
GRAPH_STEP_HIGH="${GRAPH_STEP_HIGH:-32}"

die() { echo "[FAIL] $*" >&2; exit 1; }

[[ -x "$PY" ]] || die "找不到解释器 $PY（用 PY=/path/to/python 指定）"

# ---- 模型目录：没显式给就在 ~/models 与 HF 缓存里找 ----
if [[ -z "${MODEL:-}" ]]; then
    # 1) 先找 ~/models/<name>/config.json（深度 2）
    mapfile -t CANDS < <(find "$HOME/models" -maxdepth 2 -name config.json \
        -printf '%h\n' 2>/dev/null | sort || true)
    # 2) 再找 HF 缓存：~/.cache/huggingface/hub/models--*/snapshots/*/config.json
    if [[ ${#CANDS[@]} -eq 0 ]]; then
        mapfile -t CANDS < <(find "$HOME/.cache/huggingface/hub" -maxdepth 4 \
            -name config.json -printf '%h\n' 2>/dev/null | sort || true)
    fi
    if [[ ${#CANDS[@]} -eq 0 ]]; then
        cat >&2 <<EOF
[FAIL] 没找到任何 HF 模型目录（要有 config.json）。找过这两处：
         $HOME/models/*/
         $HOME/.cache/huggingface/hub/models--*/snapshots/*/

  下载（国内建议走镜像）：
    export HF_ENDPOINT=https://hf-mirror.com
    $PY -m pip install -U huggingface_hub
    $PY -c 'from huggingface_hub import snapshot_download as d; d("Qwen/Qwen2.5-0.5B-Instruct", local_dir="'"$HOME"'/models/Qwen2.5-0.5B-Instruct")'

  或者显式指定：MODEL=/path/to/model bash run_server.sh
EOF
        exit 1
    fi
    # 优先选路径里带 qwen 的；否则取第一个
    MODEL=""
    for c in "${CANDS[@]}"; do
        if [[ "${c,,}" == *qwen* ]]; then MODEL="$c"; break; fi
    done
    [[ -n "$MODEL" ]] || MODEL="${CANDS[0]}"
    echo "[info] 自动选中模型：$MODEL"
    if [[ ${#CANDS[@]} -gt 1 ]]; then
        echo "[info] 其它候选：$(printf '%s ' "${CANDS[@]:1}")"
    fi
fi

[[ -d "$MODEL" ]] || die "模型目录不存在：$MODEL"
[[ -f "$MODEL/config.json" ]] || die "$MODEL 里没有 config.json —— 这是 HF 模型目录吗？"

# ---- 依赖 + 纯 Python 自检（服务起不来时先看这里，比看 uvicorn 的栈快）----
echo "[1/2] 依赖与模块自检"
"$PY" - <<'PY' || exit 1
import importlib.util, sys
missing = [m for m in ("torch", "transformers", "fastapi", "uvicorn", "httpx")
           if importlib.util.find_spec(m) is None]
if missing:
    print("  [FAIL] 缺依赖：" + ", ".join(missing), file=sys.stderr)
    print("        " + sys.executable + " -m pip install -r requirements-serving.txt",
          file=sys.stderr)
    raise SystemExit(1)
import blocks, scheduler, runtime, protocol, kvquant, stats, workload  # noqa: F401
print("  依赖齐全 · blocks/scheduler/runtime/protocol/kvquant/stats/workload 可导入")
PY

echo "[2/2] 起服务 http://0.0.0.0:$PORT  （模型 $MODEL）"
ARGS=(--model "$MODEL" --host 0.0.0.0 --port "$PORT"
      --num-blocks "$NUM_BLOCKS" --block-size "$BLOCK_SIZE"
      --max-running "$MAX_RUNNING" --kv-dtype "$KV_DTYPE")
[[ "$INT8_WEIGHTS" == "1" ]] && ARGS+=(--int8-weights --int8-keep "$INT8_KEEP" --int8-alpha "$INT8_ALPHA")
[[ "$COMPILE" == "1" ]] && ARGS+=(--compile-decode)
[[ "$GRAPH" == "1" ]] && ARGS+=(--graph)
[[ "$GRAPH" == "1" && "$GRAPH_STEP_HIGH" != "0" ]] && ARGS+=(--graph-step-high "$GRAPH_STEP_HIGH")
[[ "$KV_DTYPE" == "int8" ]] && ARGS+=(--calib-prompt "请用一句话介绍你自己。")
exec "$PY" server.py "${ARGS[@]}"
