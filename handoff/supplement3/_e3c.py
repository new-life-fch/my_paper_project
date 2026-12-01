"""E3c：9 个条件按 Σσ 分三组汇总。"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/root/autodl-tmp/my_paper_project/handoff/supplement")
from _common import load, SC

ROOT = Path("/root/autodl-tmp/my_paper_project")
OUT = ROOT / "handoff/supplement3/tables"
TAG = "qwen25_7b_inst"
base = load(SC / f"{TAG}_val_rag_strict_a0.0.jsonl")
CONDS = [("random_early_heads", "k20randearly", 1.678),
         ("ch4_heads", "k20ch4", 33.992), ("ch3_heads", "k20ch3", 20.609),
         ("random_heads", "k20rand", 17.868), ("bottom_heads", "k20bottom", 41.318),
         ("ch4_heads_random_dir", "k20ch4rdir", 33.992), ("random_heads_random_dir", "k20randrdir", 17.868),
         ("sigma_max_among_high_auc", "k20sigmamax", 117.605), ("sigma_top20", "k20sigmatop", 126.733)]


def groups_for(s):
    if s < 2:
        return "<2"
    if s <= 41.5:
        return "17-41"
    return ">110"


rows = []
for tau in ("71.5", "136.0"):
    vals = {}
    for name, pref, sig in CONDS:
        f = sorted(SC.glob(f"{TAG}_{pref}_nm{tau}_val_edit_strict_a*.jsonl"))[-1]
        d = load(f)
        qs = sorted(set(base) & set(d))
        vals[name] = (sig, 100 * np.mean([d[q]["f1"] - base[q]["f1"] for q in qs]))
    for g in ("<2", "17-41", ">110"):
        items = [(n, s, v) for n, (s, v) in vals.items() if groups_for(s) == g]
        if not items:
            continue
        ds = [v for _, _, v in items]
        rows.append([tau, g, len(items), f"{min(s for _, s, _ in items):.2f}",
                     f"{max(s for _, s, _ in items):.2f}", f"{np.mean(ds):+.4f}",
                     f"{min(ds):+.4f}", f"{max(ds):+.4f}",
                     ";".join(n for n, _, _ in items)])
        print(f"{tau} {g:6s} n={len(items)} dF1 mean {np.mean(ds):+.2f} range [{min(ds):+.2f},{max(ds):+.2f}]")

with (OUT / "t_sigma_groups.tsv").open("w", encoding="utf-8") as f:
    f.write("tau\tgroup\tn_conditions\tsum_sigma_min\tsum_sigma_max\tdelta_f1_mean\t"
            "delta_f1_min\tdelta_f1_max\tconditions\n")
    for r in rows:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# E3c: 9 个条件（7 已有 + 2 新）× 2 档按 Σσ 分组；组内离散用于判断组间差异是否可分辨\n")
print("rows", len(rows))
