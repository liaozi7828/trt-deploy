"""_p121_real_workload.py —— 真实语料 + 开环到达 + 变长输入输出，在同一次运行里
把服务侧的「优化阶梯」逐级量一遍（同一台引擎，只升不降）。

之前的数字（§0.6/§0.8/§0.10）都是「N 条等长 prompt 一口气全提交」。真实服务是：
请求按某个 QPS 陆续到达、prompt 长度各不相同、输出长短不一、多轮对话共享同一段
system prompt。这里把这些补上，然后按阶梯量：

    base     wave 准入 + eager（无图、无编译）
    cont     + continuous batching
    prefix   + 前缀缓存（共享的 system prompt 那一段命中）
    graph    + CUDA Graph
    compile  + torch.compile(decode)
    int8     + int8 W8A8（keep o/down/k/v 留 fp16，head 留 fp16，alpha=0.5）

每一步只改一个旋钮，前一步是下一步的基线。单进程、同一台引擎、同一批 prompt
与同一组到达时刻（配对）。

注意：这段代码不可逆 —— int8 会替换 nn.Linear，图/编译也只能加不能降。所以
「臂」必须按从弱到强的顺序跑，后面不能再量前面（这是「同一次运行」的代价）。

用法：
    python _p121_real_workload.py --model "$M" --requests 64 --qps 2,8,32 \
        --rounds 1 --tag real
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

import calib_text  # noqa: E402
from _p2_sched import GpuSampler  # noqa: E402
from _p23_scale import calibrate, parse_sizes_wide  # noqa: E402
from engine import PagedEngine  # noqa: E402
from runtime import RuntimeConfig, ServingRuntime  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "data"

# 一条"生产过程"里常见的 system prompt（约 100 token），所有请求共享。
SYSTEM = (
    "你是一名严谨、专业的中文技术助手，服务于一家公司的内部知识问答系统。"
    "你会收到用户的问题，有时还会附上一段参考资料。回答时必须遵守以下规则："
    "第一，只依据用户提供的资料和常识作答，资料中没有的信息要明确说明“资料未提及”，"
    "不要编造；第二，回答要简洁准确，尽量使用条目化表达；第三，涉及数字、结论和"
    "专有名词时，要保留原文的表述，不要随意改写；第四，如果问题涉及代码或命令，"
    "请使用代码块；第五，回答要完整清晰，必要时分点说明；第六，保持语气专业、客观、友好。"
)

QUESTIONS = [
    "这段资料主要在说什么？",
    "请用三点概括上面的内容。",
    "文中提到的关键数字有哪些？请列出来。",
    "这段资料里对显存和带宽的讨论结论是什么？",
    "如果把这段资料压缩成一句话，应该怎么说？",
    "作者认为哪种优化最有效？为什么？",
    "请解释文中提到的 KV cache 是什么。",
    "这段资料里有哪些否定性结论（试过但没用的方案）？",
    "文中如何描述前缀缓存？",
    "请把这段技术说明改写成给新人的解释。",
    "文中提到了哪些可以降低延迟的手段？",
    "这段话里有哪些结论是带条件的？条件是什么？",
]

#: 每一级的定义：admit=准入模式，prefix=是否开前缀缓存，level=引擎升级到第几档
ARM_DEFS = {
    "base": {"admit": "wave", "prefix": False, "level": 0},
    "cont": {"admit": "continuous", "prefix": False, "level": 1},
    "prefix": {"admit": "continuous", "prefix": True, "level": 2},
    "graph": {"admit": "continuous", "prefix": True, "level": 3},
    "compile": {"admit": "continuous", "prefix": True, "level": 4},
    "int8": {"admit": "continuous", "prefix": True, "level": 5},
}


def pct(xs: list[float] | list[int], p: float) -> float:
    """线性插值分位数（同 `_p23_scale.pct` 的口径）。"""
    if not xs:
        return 0.0
    ys = sorted(xs)
    k = (len(ys) - 1) * p
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return float(ys[lo])
    return float(ys[lo] * (hi - k) + ys[hi] * (k - lo))


def parse_ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


# ---------------------------------------------------------------- 语料与负载
def load_corpus(tok, root: Path, min_tokens: int = 200) -> list[tuple[str, list[int]]]:
    docs: list[tuple[str, list[int]]] = []
    for p in sorted(root.glob("*.md")):
        try:
            text = p.read_text(encoding="utf-8")
        except Exception:                       # noqa: BLE001
            continue
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) >= min_tokens:
            docs.append((p.name, list(ids)))
    docs.sort(key=lambda x: -len(x[1]))
    return docs


def encode_chat(tok, system: str, user: str) -> list[int]:
    """把一轮对话编码成 token id（Qwen chat template）。"""
    msgs = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    out = tok.apply_chat_template(msgs, tokenize=True,
                                  add_generation_prompt=True)
    ids = out["input_ids"] if hasattr(out, "keys") else out
    if isinstance(ids, list) and ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return [int(x) for x in ids]


def make_items(tok, docs: list[tuple[str, list[int]]], n: int, seed: int,
               max_model_len: int) -> list[dict]:
    """造 n 条混合长度的请求：35% 短问答、40% 中资料、25% 长资料。"""
    rng = random.Random(seed)
    items: list[dict] = []
    for i in range(n):
        r = rng.random()
        if r < 0.35 or not docs:
            cls = "qa"
            user = rng.choice(QUESTIONS)
        elif r < 0.75:
            cls = "doc_med"
            user = _doc_user(tok, docs, rng, 96, 320)
        else:
            cls = "doc_long"
            user = _doc_user(tok, docs, rng, 384, 832)
        ids = encode_chat(tok, SYSTEM, user)
        # 输出长度：对数正态（中位 56），裁到 [16, 128]，再受 max_model_len 约束
        out_len = int(round(math.exp(rng.gauss(math.log(56.0), 0.5))))
        out_len = max(16, min(128, out_len))
        out_len = max(16, min(out_len, max_model_len - len(ids) - 16))
        items.append({"prompt": ids, "out": out_len, "cls": cls})
    return items


def _doc_user(tok, docs: list[tuple[str, list[int]]], rng: random.Random,
              lo: int, hi: int) -> str:
    name, ids = rng.choice(docs)
    L = min(rng.randint(lo, hi), len(ids))
    st = rng.randint(0, max(0, len(ids) - L))
    doc = tok.decode(ids[st:st + L], skip_special_tokens=True)
    q = rng.choice(QUESTIONS)
    return ("请阅读以下资料，然后回答问题。\n\n【资料】\n" + doc
            + "\n\n【问题】\n" + q)


def make_arrivals(n: int, qps: int, seed: int) -> list[float]:
    """开环 Poisson 到达时刻（秒，相对第一个到达）。qps<=0 表示全同时 burst。"""
    if qps <= 0:
        return [0.0 for _ in range(n)]
    rng = random.Random(seed * 1000003 + qps)
    out: list[float] = []
    t = 0.0
    for _ in range(n):
        out.append(t)
        t += rng.expovariate(float(qps))
    return out


# ---------------------------------------------------------------- 一轮测量
def run_load(eng, items: list[dict], arrivals: list[float], args,
             cfg_kw: dict, arm: str, qps: int, rnd: int) -> dict:
    rt = ServingRuntime(eng, RuntimeConfig(**cfg_kw))

    # 预热：两条短请求，把 Triton/编译/图相关的首次开销吃掉（不计入结果）
    warm = [rt.submit(list(range(9000, 9032)), max_new=4) for _ in range(2)]
    while any(not h.done for h in warm):
        if not rt.step_once():
            time.sleep(0.0005)
    rt.n_steps = 0

    cnt = {"prefill_rows": 0, "prefill_tokens": 0, "decode_rows": 0,
           "prefill_ms": 0.0, "decode_ms": 0.0,
           "prefill_calls": 0, "decode_calls": 0}
    orig_pf, orig_pfr, orig_dc = eng.prefill, eng.prefill_rows, eng.decode

    def pf_wrap(*a, **kw):
        chunk = kw.get("chunk", a[1] if len(a) > 1 else [])
        cnt["prefill_rows"] += 1
        cnt["prefill_tokens"] += len(chunk)
        t = time.perf_counter()
        out = orig_pf(*a, **kw)
        cnt["prefill_ms"] += (time.perf_counter() - t) * 1000.0
        cnt["prefill_calls"] += 1
        return out

    def pfr_wrap(*a, **kw):
        rids = kw.get("rids", a[0] if a else [])
        chunks = kw.get("chunks", a[1] if len(a) > 1 else [])
        cnt["prefill_rows"] += len(rids)
        cnt["prefill_tokens"] += sum(len(c) for c in chunks)
        t = time.perf_counter()
        out = orig_pfr(*a, **kw)
        cnt["prefill_ms"] += (time.perf_counter() - t) * 1000.0
        cnt["prefill_calls"] += 1
        return out

    def dc_wrap(*a, **kw):
        rids = kw.get("rids", a[0] if a else [])
        cnt["decode_rows"] += len(rids)
        t = time.perf_counter()
        out = orig_dc(*a, **kw)
        cnt["decode_ms"] += (time.perf_counter() - t) * 1000.0
        cnt["decode_calls"] += 1
        return out

    handles: list = []
    n = len(items)
    next_i = 0
    step_ms: list[float] = []
    running_peak = 0
    t0 = time.perf_counter()
    eng.prefill, eng.prefill_rows, eng.decode = pf_wrap, pfr_wrap, dc_wrap
    try:
        with GpuSampler() as sampler:
            while next_i < n or any(not h.done for h in handles):
                now = time.perf_counter() - t0
                while next_i < n and arrivals[next_i] <= now:
                    it = items[next_i]
                    handles.append(rt.submit(it["prompt"], max_new=it["out"]))
                    next_i += 1
                if (next_i < n and rt.sched.n_running == 0
                        and rt.sched.n_waiting == 0):
                    gap = arrivals[next_i] - (time.perf_counter() - t0)
                    if gap > 0:
                        time.sleep(min(gap, 0.002))
                    continue
                t1 = time.perf_counter()
                busy = rt.step_once()
                if busy:
                    step_ms.append((time.perf_counter() - t1) * 1000.0)
                if not busy:
                    time.sleep(0.0005)
                if rt.sched.n_running > running_peak:
                    running_peak = rt.sched.n_running
        wall = time.perf_counter() - t0
    finally:
        eng.prefill, eng.prefill_rows, eng.decode = orig_pf, orig_pfr, orig_dc

    snap = rt.snapshot()
    tokens = sum(len(h.tokens) for h in handles)
    ttft = [h.ttft_ms for h in handles if h.ttft_ms > 0]
    itl = [h.itl_ms for h in handles if h.itl_ms > 0]
    e2e = [h.e2e_ms for h in handles if h.e2e_ms > 0]
    queue = [h.queue_ms for h in handles if h.queue_ms >= 0]
    out_len = [len(h.tokens) for h in handles]
    return {
        "arm": arm, "qps": qps, "round": rnd, "n": n,
        "wall_s": wall,
        "tokens": tokens,
        "tok_s": tokens / wall if wall > 0 else 0.0,
        "req_s": n / wall if wall > 0 else 0.0,
        "out_len_p50": pct(out_len, 0.5),
        "ttft_ms": {"p50": pct(ttft, 0.5), "p95": pct(ttft, 0.95),
                    "p99": pct(ttft, 0.99)},
        "itl_ms": {"p50": pct(itl, 0.5), "p95": pct(itl, 0.95),
                   "p99": pct(itl, 0.99)},
        "e2e_ms": {"p50": pct(e2e, 0.5), "p95": pct(e2e, 0.95),
                   "p99": pct(e2e, 0.99)},
        "queue_ms_p50": pct(queue, 0.5),
        "step_ms": {"median": pct(step_ms, 0.5), "p95": pct(step_ms, 0.95)},
        "steps": rt.n_steps,
        "gpu_util_pct": sampler.mean,
        "prefill_rows": cnt["prefill_rows"],
        "prefill_tokens": cnt["prefill_tokens"],
        "decode_rows": cnt["decode_rows"],
        "prefill_ms": round(cnt["prefill_ms"], 1),
        "decode_ms": round(cnt["decode_ms"], 1),
        "prefill_calls": cnt["prefill_calls"],
        "decode_calls": cnt["decode_calls"],
        "prefix_hit_tokens": snap["prefix_hit_tokens"],
        "kv_peak_blocks": snap["kv"]["peak"],
        "preempted": snap["preempted"],
        "running_peak": running_peak,
        "finish_eos": sum(1 for h in handles if h.finish_reason == "eos"),
        "finish_max_new": sum(1 for h in handles if h.finish_reason == "max_new"),
    }


# ---------------------------------------------------------------- 真实 prompt 精度
def collect_logits(eng, prompts: list[list[int]]) -> list[torch.Tensor]:
    """在真实 prompt 上取下一个 token 的 logits（口径同 `_p75.accuracy`）。

    先 `prefill` 把真实 KV 写进池子，再 `decode` 一步，最后直接调 `eng.model`
    取 logits —— 这样对比的不是"假状态"，而是真实推理路径上的 logits。
    """
    out: list[torch.Tensor] = []
    bs = eng.block_size
    with torch.no_grad():
        for p in prompts:
            need = -(-(len(p) + 4) // bs)
            if need > eng.num_blocks:
                raise RuntimeError(f"prompt 太长：需要 {need} 块 > {eng.num_blocks}")
            blocks = list(range(eng.num_blocks - need, eng.num_blocks))
            eng.prefill(0, p, 0, blocks)
            eng.decode([0], [p[-1]], [len(p)], [blocks])
            lg = eng.model(input_ids=eng.ids[:1], position_ids=eng.pos[:1],
                           use_cache=False, return_dict=True).logits[0, -1, :]
            out.append(lg.float().cpu())
    return out


def compare_logits(ref: list[torch.Tensor],
                   cur: list[torch.Tensor]) -> dict:
    n = len(ref)
    num = 0.0
    den = 0.0
    top1 = 0
    top5 = 0
    for a, b in zip(ref, cur):
        num += float((b - a).pow(2).sum())
        den += float(a.pow(2).sum())
        top1 += int(b.argmax() == a.argmax())
        i5 = torch.topk(b, 5, -1).indices
        j5 = torch.topk(a, 5, -1).indices
        top5 += int((i5.unsqueeze(-1) == j5.unsqueeze(1)).any(-1).any())
    rel = math.sqrt(num / den) if den > 0 else 0.0
    return {"n": n, "rel": rel, "top1": 100.0 * top1 / n,
            "top5": 100.0 * top5 / n}


# ---------------------------------------------------------------- 主流程
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--qps", default="2,8,32",
                    help="开环到达率列表（逗号分隔）；0 表示全同时 burst")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-rows", type=int, default=0,
                    help="引擎最大行数；0 = 取 requests 向上取 16 的倍数")
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--prefill-tokens", type=int, default=1024)
    ap.add_argument("--prefill-batch", type=int, default=16)
    ap.add_argument("--prefill-chunks", default="0",
                    help="prefill_chunk 列表（逗号分隔）；0 = 不平分预算")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--num-blocks", type=int, default=0,
                    help="KV 池块数；0 = 按 max_rows × 最长请求自动取 1024 的倍数")
    ap.add_argument("--graph-step-high", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--keep", default="o_proj,down_proj,k_proj,v_proj")
    ap.add_argument("--arms", default="base,cont,prefix,graph,compile,int8")
    ap.add_argument("--acc", action=argparse.BooleanOptionalAction, default=True,
                    help="在真实 prompt 上比一下 int8 与 fp16 的 logits（默认开）")
    ap.add_argument("--acc-prompts", type=int, default=12)
    ap.add_argument("--tag", default="real")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARM_DEFS:
            raise SystemExit(f"未知臂 {a}（可选：{','.join(ARM_DEFS)}）")
    levels = [ARM_DEFS[a]["level"] for a in arms]
    if levels != sorted(levels):
        raise SystemExit(f"臂必须按从弱到强的顺序跑（不可逆），收到 {arms}")
    qps_list = parse_ints(args.qps)
    if not qps_list:
        raise SystemExit("--qps 不能为空")
    chunk_list = parse_ints(args.prefill_chunks)
    if not chunk_list:
        raise SystemExit("--prefill-chunks 不能为空")

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    docs = load_corpus(tok, Path(__file__).resolve().parent)
    if not docs:
        raise SystemExit("语料为空：p6 目录里没有 >=200 token 的 .md 文件")
    items = make_items(tok, docs, args.requests, args.seed, args.max_model_len)
    arrivals = {q: make_arrivals(len(items), q, args.seed) for q in qps_list}

    max_prompt = max(len(it["prompt"]) for it in items)
    max_new = max(it["out"] for it in items)
    max_rows = args.max_rows or (-(-len(items) // 16) * 16)
    per_req = -(-(max_prompt + max_new + 16) // args.block_size)
    need_blocks = per_req * max_rows
    num_blocks = args.num_blocks or (-(-need_blocks // 1024) * 1024)
    sizes = parse_sizes_wide(max_rows, args.graph_step_high)

    classes = {c: sum(1 for it in items if it["cls"] == c)
               for c in ("qa", "doc_med", "doc_long")}
    prompt_lens = [len(it["prompt"]) for it in items]
    print(f"负载：{len(items)} 条 · 语料 {len(docs)} 篇（{sum(len(d[1]) for d in docs)} token）"
          f" · 类别 {classes} · prompt 中位 {pct(prompt_lens, 0.5):.0f} "
          f"最大 {max_prompt} · 输出最大 {max_new}", flush=True)
    print(f"引擎：max_rows={max_rows} · num_blocks={num_blocks} · sizes={sizes}",
          flush=True)
    print(f"臂：{arms} · qps {qps_list} × rounds {args.rounds}", flush=True)

    out_path = Path(args.out) if args.out else OUT_DIR / f"real_workload_{args.tag}.json"
    meta = {
        "config": vars(args),
        "corpus_docs": [d[0] for d in docs],
        "items": {
            "n": len(items),
            "classes": classes,
            "prompt_len_p50": pct(prompt_lens, 0.5),
            "prompt_len_max": max_prompt,
            "out_len_max": max_new,
            "system_tokens": len(encode_chat(tok, SYSTEM, "你好")),
        },
        "runs": [],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        out_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                            encoding="utf-8")

    cal0 = calibrate()
    print(f"当前算力 {cal0:.1f} TFLOP/s；建引擎……", flush=True)
    t_build = time.perf_counter()
    eng = PagedEngine(args.model, num_blocks=num_blocks, block_size=args.block_size,
                      max_rows=max_rows)
    print(f"  engine 建好 {time.perf_counter() - t_build:.1f} s", flush=True)

    state = {"graph": False, "compile": False, "int8": False}
    ref_logits: list[torch.Tensor] | None = None
    acc_prompts = [items[i]["prompt"]
                   for i in range(0, len(items),
                                  max(1, len(items) // max(1, args.acc_prompts)))][:args.acc_prompts]
    calib_ids = tok(calib_text.CALIB_LONG, add_special_tokens=False)["input_ids"]

    for arm in arms:
        d = ARM_DEFS[arm]
        if d["level"] >= 3 and not state["graph"]:
            eng.capture(sizes)
            state["graph"] = True
            print(f"  CUDA Graph：{len(eng.graph_sizes)} 张 {list(eng.graph_sizes)}",
                  flush=True)
        if d["level"] >= 4 and not state["compile"]:
            eng.enable_compile_decode()
            eng.capture(sizes)
            state["compile"] = True
            print(f"  compile(decode) + 重新捕获 {len(eng.graph_sizes)} 张图",
                  flush=True)
        if d["level"] >= 5 and not state["int8"]:
            if args.acc:
                try:
                    ref_logits = collect_logits(eng, acc_prompts)
                    print(f"  fp16 参考 logits：{len(ref_logits)} 条真实 prompt",
                          flush=True)
                except Exception as e:           # noqa: BLE001
                    print(f"  fp16 参考 logits 失败，跳过精度检查：{e}", flush=True)
                    ref_logits = None
            sm = eng.calibrate_int8(calib_ids, alpha=args.alpha)
            n = eng.enable_int8(layers=True, head=False,
                                keep=tuple(s for s in args.keep.split(",") if s),
                                smooth=sm)
            eng.enable_compile_decode()
            eng.capture(sizes)
            state["int8"] = True
            print(f"  int8：{n} 个 Linear 换掉，head fp16，keep {args.keep}，"
                  f"alpha {args.alpha}", flush=True)
            if args.acc and ref_logits is not None:
                try:
                    cur = collect_logits(eng, acc_prompts)
                    acc = compare_logits(ref_logits, cur)
                    meta["acc"] = dict(acc, calibration="CALIB_LONG",
                                       prompts="real", prompts_n=len(acc_prompts))
                    print(f"  int8 真实 prompt：rel {acc['rel']:.5f} · "
                          f"top-1 {acc['top1']:.1f}% · top-5 {acc['top5']:.1f}%",
                          flush=True)
                except Exception as e:           # noqa: BLE001
                    print(f"  int8 logits 对比失败：{e}", flush=True)

        cfg_kw = dict(
            num_blocks=num_blocks,
            block_size=args.block_size,
            max_running=max_rows,
            max_waiting=1024,
            max_prefill_tokens=args.prefill_tokens,
            max_prefill_batch=args.prefill_batch,
            default_max_new=max_new,
            max_model_len=args.max_model_len,
            admit_mode=d["admit"],
            prefix_cache=d["prefix"],
            eos_token=tok.eos_token_id,
            request_timeout_s=900.0,
        )
        for rnd in range(args.rounds):
            for chunk in chunk_list:
                for q in qps_list:
                    cal_b = calibrate()
                    kw = dict(cfg_kw, prefill_chunk=chunk)
                    r = run_load(eng, items, arrivals[q], args, kw, arm, q, rnd)
                    cal_a = calibrate()
                    r["cal_before"] = cal_b
                    r["cal_after"] = cal_a
                    r["prefill_chunk"] = chunk
                    meta["runs"].append(r)
                    save()
                    print(f"  [{arm} qps={q} chunk={chunk} r={rnd}] "
                          f"{r['tok_s']:.1f} tok/s · "
                      f"TTFT p50 {r['ttft_ms']['p50']:.0f} ms · "
                      f"ITL p50 {r['itl_ms']['p50']:.1f} ms · "
                      f"步 p50 {r['step_ms']['median']:.1f} ms · "
                      f"util {r['gpu_util_pct']:.0f}% · "
                      f"prefix 命中 {r['prefix_hit_tokens']} · "
                      f"prefill {r['prefill_ms']:.0f} ms/{r['prefill_calls']} 次 · "
                      f"decode {r['decode_ms']:.0f} ms/{r['decode_calls']} 次",
                      flush=True)

    # ------------------------------------------------------------ 汇总打印
    base = arms[0]
    for chunk in chunk_list:
        runs = [r for r in meta["runs"] if r.get("prefill_chunk", 0) == chunk]
        print(f"\n=== 汇总 prefill_chunk={chunk}（每格取轮中位）===")
        header = f"{'qps':>5} " + " ".join(f"{a:>9}" for a in arms)
        print(header)
        for q in qps_list:
            cells = []
            for a in arms:
                rs = sorted([r["tok_s"] for r in runs
                             if r["arm"] == a and r["qps"] == q])
                cells.append(f"{pct(rs, 0.5):9.1f}")
            print(f"{q:>5} " + " ".join(cells))
        print("\n相对 base 的倍数：")
        print(header)
        for q in qps_list:
            b = pct(sorted([r["tok_s"] for r in runs
                            if r["arm"] == base and r["qps"] == q]), 0.5)
            cells = []
            for a in arms:
                v = pct(sorted([r["tok_s"] for r in runs
                                if r["arm"] == a and r["qps"] == q]), 0.5)
                cells.append(f"{v / b if b else 0:9.3f}")
            print(f"{q:>5} " + " ".join(cells))
    save()
    print(f"\n写入 {out_path}", flush=True)


if __name__ == "__main__":
    main()
