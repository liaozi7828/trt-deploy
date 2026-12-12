"""大 batch + 长上下文下，把「计算」也换成 int8（W8A8）值不值？（`_p95_int8_ctx_ab.py`）

`_p81` 只把 int8 用在短上下文（prompt 256/384）的并发上；长上下文那条线（`_p82`/`_p84`）
只换过 **KV 池**（存 int8、读的时候反量化），**没有把 GEMM 也换成 int8**。这个脚本补上：

四个 arm，都在同一进程里顺序跑（引擎各建一台，规避 CUDA Graph 捕获后改不动计算的限制）：

    fp16       池 fp16 + 计算 fp16            —— 基线
    int8w      池 fp16 + 计算 int8 W8A8       —— 只量化计算
    int8kv     池 int8 + 计算 fp16            —— 只量化存储（已有能力）
    int8w_kv   池 int8 + 计算 int8            —— 两个都上

每个 arm 依次做：
1. **精度**：同样的 8 条 8k prompt、greedy 出 16 个 token，与 fp16 基线逐 token 比对
   （匹配率 / 完全一致条数 / 最长公共前缀）；
2. **性能**：`_p23_scale.run_one`（走 ServingRuntime，含批量 prefill、compile(decode)、
   多尺寸图、前缀缓存），得到 tok/s、一步 p50、TTFT p50、util；
3. 每臂前后各量一次 2048³ matmul 算力，给出**时钟归一化**后的 tok/s —— 这台机
   1560→457 MHz 的飘移能差 2–4 倍，不归一化不能比。

用法（WSL，先 bash _w0_cp.sh）：
    ~/.venvs/torch/bin/python _p95_int8_ctx_ab.py --model "$M" --rows 48 --prompt-len 8192
输出：data/int8_ctx_ab.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# 精度那一关必须走确定性路径：这台机 fp16 自己跑两遍，多行 decode 的 argmax
# 都能差 30–47%（cuBLAS split-K 的归约顺序），噪声地板比要测的效应还大。
# 见 `_p64_fp8_accuracy.py` 的同一招：CUBLAS_WORKSPACE_CONFIG + 确定性算法。
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch  # noqa: E402
from _p0_profile import GpuSampler  # noqa: E402
from _p22_limit import build_items, parse_ints  # noqa: E402
from _p23_scale import calibrate, parse_sizes_wide, run_one  # noqa: E402
from engine import PagedEngine  # noqa: E402
from runtime import RuntimeConfig, ServingRuntime  # noqa: E402

OUT = Path(__file__).resolve().parent / "data" / "int8_ctx_ab.json"

# arm -> (池 dtype, 计算是否 int8)
ARMS = {
    "fp16": ("fp16", False),
    "fp16b": ("fp16", False),      # 噪声地板：同配置再跑一遍 fp16，看逐 token 一致率能不能到 100%
    "int8w": ("fp16", True),
    "int8kv": ("int8", False),
    "int8w_kv": ("int8", True),
}


def _prefill_chunked(eng, rid: int, prompt: list[int], blocks: list[int],
                     chunk: int = 512) -> int:
    """按 `chunk` 分片 prefill，返回最后一个位置的 argmax。

    为什么要分片：`prefill_rows`/`prefill` 会把**整个 chunk 的 logits** 都算出来
    （8k token × 151936 词表 × fp16 ≈ 2.5 GiB），8 行一起喂直接 OOM（实测
    `Tried to allocate 18.55 GiB`）。切成 512 一片，logits 只有 150 MiB。
    """
    tok = 0
    for s in range(0, len(prompt), chunk):
        tok = eng.prefill(rid, prompt[s:s + chunk], s, blocks)
    return tok


def run_teacher(eng, prompts: list[list[int]], n_new: int, pool_blocks: list[list[int]],
                base: list[list[int]] | None = None):
    """教师强制（teacher forcing）地走 `n_new` 步，返回 (序列, 逐 token 一致数, 步数)。

    `base=None` 时**自由跑**（greedy 自己产生轨迹，fp16 基线用）；
    给了 `base` 时每一步都喂**基线的 token**，于是两张卡/两种精度看到的是
    完全相同的前缀，比到的就是"同一步的 argmax 一不一样"—— 这才是干净的
    top-1 一致率；如果让两边各自自由跑，错一个 token 后面就全错，量到的是
    "序列发散速度"，不是数值误差。

    prefill 逐行分片做（见 `_prefill_chunked`），decode 才把各行合批。
    """
    rids = list(range(len(prompts)))
    L = len(prompts[0])
    first = {r: _prefill_chunked(eng, r, prompts[r], pool_blocks[r]) for r in rids}
    seq = [[int(first[r])] for r in rids]
    agree = 0
    steps = 0
    for k in range(1, n_new):
        fed = [(base[r][k - 1] if base is not None else seq[r][k - 1]) for r in rids]
        outs = eng.decode(rids, fed, [L + k - 1] * len(rids), pool_blocks)
        for r in rids:
            t = int(outs[r])
            if base is not None:
                steps += 1
                agree += int(t == base[r][k])
            seq[r].append(t)
    return seq, agree, steps


def load_text_ids(tok, path: Path) -> list[int]:
    """把一段真实文本切成 token id（精度用真文本，别用 build_items 的假 id）。"""
    txt = path.read_text(encoding="utf-8", errors="ignore")
    return [int(t) for t in tok(txt, add_special_tokens=False)["input_ids"]]


def text_windows(ids: list[int], n: int, length: int) -> list[list[int]]:
    """从长文本里切 `n` 段互不重叠的窗口（不够长就重复铺）。"""
    if len(ids) < length * n:
        reps = (length * n) // max(1, len(ids)) + 1
        ids = ids * reps
    return [ids[i * length:(i + 1) * length] for i in range(n)]


def cmp_tokens(base: list[list[int]], cur: list[list[int]]) -> dict:
    if not base or not cur:
        return {}
    same_pos = total_pos = 0
    exact = 0
    lcp_all = 0
    first_ok = 0
    for a, b in zip(base, cur):
        n = min(len(a), len(b))
        lcp = 0
        for i in range(n):
            if a[i] == b[i]:
                lcp += 1
            else:
                break
        lcp_all += lcp
        same_pos += sum(1 for i in range(n) if a[i] == b[i])
        total_pos += n
        exact += int(a[:n] == b[:n])
        first_ok += int(bool(n) and a[0] == b[0])
    k = max(1, len(base))
    return {
        "token_match_rate": round(same_pos / max(1, total_pos), 4),
        "first_token_rate": round(first_ok / k, 4),
        "exact_requests": f"{exact}/{k}",
        "mean_lcp": round(lcp_all / k, 2),
        "n_tokens": total_pos,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=48)
    ap.add_argument("--prompt-len", type=int, default=8192)
    ap.add_argument("--output-len", type=int, default=32)
    ap.add_argument("--shared", type=int, default=0)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--num-blocks", type=int, default=25088)
    ap.add_argument("--graph-step-high", type=int, default=16)
    ap.add_argument("--prefill-batch", type=int, default=16)
    ap.add_argument("--prefill-tokens", type=int, default=4096)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--peak", type=float, default=33.7)
    ap.add_argument("--n-body", type=float, default=391e6)
    ap.add_argument("--n-head", type=float, default=136e6)
    ap.add_argument("--acc-requests", type=int, default=8)
    ap.add_argument("--acc-tokens", type=int, default=16)
    ap.add_argument("--calib-tokens", type=int, default=2048)
    ap.add_argument("--arms", default="fp16,int8w,int8kv,int8w_kv")
    ap.add_argument("--text-file", default="",
                    help="精度样本来源（真实文本，按 --prompt-len 切窗）；留空用合成 token id")
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--no-det", dest="det", action="store_false",
                    help="关掉精度那一段的确定性算法（默认开）")
    args = ap.parse_args()

    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arm_list:
        if a not in ARMS:
            raise SystemExit(f"未知 arm {a}，可选 {list(ARMS)}")

    # 必须在**建引擎/捕获图之前**就打开，否则图里装的是非确定性核，精度那一段
    # 再打开也没用（replay 是黑盒）。perf 那一段再关掉。
    if args.det:
        torch.use_deterministic_algorithms(True)

    acc_items: list[tuple[list[int], int]] = []
    base_seq: list[list[int]] | None = None
    results = []

    for arm in arm_list:
        pool_dtype, int8_compute = ARMS[arm]
        print(f"\n===== arm {arm}（池 {pool_dtype}，计算 {'int8' if int8_compute else 'fp16'}）=====",
              flush=True)

        # ---- 1) 精度：另建一台**小引擎**，全程确定性 ----
        #   为什么要分开建：确定性算法会影响 cuBLAS 选核，把它的图拿去做性能对比
        #   就掺进了"确定性 vs 快速"的差别；反过来，非确定性的图跑精度，噪声地板
        #   能到 34%（实测）。所以精度一台小的（图只到 8 行），性能一台大的。
        if args.det:
            torch.use_deterministic_algorithms(True)
        prompts = [p for p, _ in acc_items] if acc_items else None
        if prompts is None:
            tmp = PagedEngine(args.model, num_blocks=args.block_size * 2,
                              block_size=args.block_size, max_rows=args.acc_requests,
                              kv_dtype="fp16")
            if args.text_file:
                ids = load_text_ids(tmp.tokenizer, Path(args.text_file).expanduser())
                wins = text_windows(ids, args.acc_requests, args.prompt_len)
                acc_items = [(w, args.acc_tokens) for w in wins]
                print(f"[{arm}] 精度样本：{args.text_file} 里切 {len(wins)} 段 "
                      f"{args.prompt_len} token 真文本", flush=True)
            else:
                acc_items = build_items(args.acc_requests, args.prompt_len, args.acc_tokens, 0)
                print(f"[{arm}] 精度样本：合成 token id（build_items）", flush=True)
            prompts = [p for p, _ in acc_items]
            del tmp
            torch.cuda.empty_cache()

        calib_ids = list(prompts[0][:args.calib_tokens])
        need = -(-(len(prompts[0]) + args.acc_tokens + 2) // args.block_size)
        acc_blocks = need * len(prompts) + args.block_size
        aeng = PagedEngine(args.model, num_blocks=acc_blocks, block_size=args.block_size,
                           max_rows=args.acc_requests, kv_dtype=pool_dtype)
        if pool_dtype == "int8":
            aeng.calibrate(calib_ids)
        if int8_compute:
            info = aeng.calibrate_int8(calib_ids)
            n = aeng.enable_int8(layers=True, head=True, keep=("o_proj", "down_proj"),
                                 smooth=info)
            print(f"[{arm}] int8 W8A8：替换 {n} 个 Linear，留 o_proj/down_proj 与 head 为 fp16",
                  flush=True)
        aeng.enable_compile_decode()
        aeng.capture(sizes=tuple(parse_sizes_wide(args.acc_requests, 16)))
        pool_blocks = [[r * need + j for j in range(need)] for r in range(len(prompts))]
        seq, agree, steps = run_teacher(aeng, prompts, args.acc_tokens, pool_blocks, base_seq)
        kv_small = aeng.kv_mib()
        del aeng
        gc.collect()
        torch.cuda.empty_cache()
        if pool_dtype == "int8":
            print(f"[{arm}] KV 标定完成，池 {kv_small:.1f} MiB（小引擎口径）", flush=True)

        if arm == "fp16":
            base_seq = seq
            acc = {"top1_rate": 1.0, "agree": f"{steps}/{steps}",
                   "n_requests": len(prompts), "n_new": args.acc_tokens}
        else:
            acc = {"top1_rate": round(agree / max(1, steps), 4),
                   "agree": f"{agree}/{steps}",
                   "n_requests": len(prompts), "n_new": args.acc_tokens}
        print(f"[{arm}] 精度（教师强制，真实前缀，det={args.det}）：{acc}", flush=True)

        # ---- 2) 性能：大引擎，关掉确定性 ----
        if args.det:
            torch.use_deterministic_algorithms(False)
        eng = PagedEngine(args.model, num_blocks=args.num_blocks,
                          block_size=args.block_size, max_rows=args.rows,
                          kv_dtype=pool_dtype)
        if pool_dtype == "int8":
            eng.calibrate(calib_ids)
        if int8_compute:
            info = eng.calibrate_int8(calib_ids)
            eng.enable_int8(layers=True, head=True, keep=("o_proj", "down_proj"),
                            smooth=info)
        cal_best = calibrate()
        eng.enable_compile_decode()
        eng.capture(sizes=tuple(parse_sizes_wide(args.rows, args.graph_step_high)))
        print(f"[{arm}] 性能引擎就绪，图 {len(eng._graphs)} 张，启动算力 {cal_best:.1f} TFLOP/s",
              flush=True)

        cal = calibrate()
        r = run_one(eng, args, args.rows, RuntimeConfig, ServingRuntime, GpuSampler,
                    cal=cal, cal_best=cal_best)
        r.update({"arm": arm, "pool_dtype": pool_dtype, "int8_compute": int8_compute,
                  "acc": acc, "kv_mib": round(eng.kv_mib(), 1)})
        results.append(r)
        print(f"[{arm}] {r['tok_s']:.1f} tok/s（归一 {r['tok_s_norm']:.1f}） 一步 "
              f"{r['step_ms_median']:.2f} ms  TTFT {r['ttft_p50_ms']:.1f} ms  "
              f"util {r['gpu_util_pct']:.1f}%  池 {r['kv_mib']:.0f} MiB", flush=True)

        del eng
        gc.collect()
        torch.cuda.empty_cache()

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n== 汇总 ==", flush=True)
    base = next((r for r in results if r["arm"] == "fp16"), None)
    for r in results:
        rel = (r["tok_s"] / base["tok_s"]) if base and base["tok_s"] else 0.0
        print(f"{r['arm']:>9} {r['tok_s']:>8.1f} tok/s（归一 {r['tok_s_norm']:>8.1f}）"
              f" 相对 fp16 {rel:>5.3f}×  一步 {r['step_ms_median']:>6.2f} ms"
              f"  TTFT {r['ttft_p50_ms']:>7.1f}  池 {r['kv_mib']:>6.0f} MiB"
              f"  精度 {r['acc'].get('top1_rate')}", flush=True)
    print("wrote", OUT, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
