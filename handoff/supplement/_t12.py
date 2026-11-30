"""T12：200 个随机方向的零分布与真实方向的分位。"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load, paired, SC

TAG = "qwen25_7b_inst"
OUT = Path(__file__).resolve().parent / "ch4"
base = load(SC / f"{TAG}_val_rag_strict_a0.0.jsonl")
real_edit = load(SC / f"{TAG}_val_edit_strict_a4.0.jsonl")
real = paired(base, real_edit)["diff"]

deltas = []
for i in range(200):
    f = SC / f"{TAG}_randnull{i:02d}_val_edit_strict_a4.0.jsonl"
    if not f.exists():
        print("missing", f.name); continue
    deltas.append(paired(base, load(f))["diff"])
deltas = np.array(deltas)
print(f"n={len(deltas)} real={real:.4f} mean={deltas.mean():.4f} sd={deltas.std(ddof=1):.4f} "
      f"min={deltas.min():.4f} max={deltas.max():.4f}")
pct = float((deltas < real).mean() * 100)
p_exact = (1 + int((deltas >= real).sum())) / (len(deltas) + 1)
print(f"percentile={pct:.1f} p_exact={p_exact:.4f}")
with (OUT / "t_randdir200.tsv").open("w", encoding="utf-8") as f:
    f.write("model_key\tn_dirs\treal_value\tmean\tsd\tmin\tmax\tpercentile\tp_exact\tseed\n")
    f.write(f"{TAG}\t{len(deltas)}\t{real:.4f}\t{deltas.mean():.4f}\t{deltas.std(ddof=1):.4f}\t"
            f"{deltas.min():.4f}\t{deltas.max():.4f}\t{pct:.4f}\t{p_exact:.4f}\t7\n")
    f.write("# T12: val 545，K=32 com 头、alpha=4，随机方向同头同 σ；前 20 个与旧零分布相同（seed=7）；"
            "percentile=随机值小于真实值的比例；p_exact=(1+#{rand>=real})/(n+1)\n")
print("saved")
