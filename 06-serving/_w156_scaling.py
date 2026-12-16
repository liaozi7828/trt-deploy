"""打印 int8_scaling.json 的 M × label 速度比：python _w156_scaling.py"""
import json

d = json.load(open("data/int8_scaling.json"))
for cfg in d["configs"]:
    cells = cfg["cells"]
    ms = [c["M"] for c in cells]
    print(f"\n{cfg['label']}  N={cfg['N']} K={cfg['K']} — {cfg.get('desc', '')}")
    print("   M    :", " ".join(f"{m:>7d}" for m in ms))
    print("   net  :", " ".join(f"{c['net']:>7.3f}" for c in cells),
          "(int8/fp16 时间比，<1 是 int8 快)")
    print("   quant:", " ".join(f"{c['quant']:>7.3f}" for c in cells))
    print("   gemm :", " ".join(f"{c['gemm_ms']:>7.3f}" for c in cells))
    print("   fp16 :", " ".join(f"{c['fp16']:>7.3f}" for c in cells))
