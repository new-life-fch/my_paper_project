"""E3a：高 σ 条件与 bottom/ch4 的查询级配对差值（只读已有分数）。"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/root/autodl-tmp/my_paper_project/handoff/supplement")
from _common import load, SC

ROOT = Path("/root/autodl-tmp/my_paper_project")
OUT = ROOT / "handoff/supplement3/tables"
TAG = "qwen25_7b_inst"
SCORE = {"sigmamax": "k20sigmamax", "sigmatop": "k20sigmatop", "bottom": "k20bottom", "ch4": "k20ch4",
         "deep": "k20deep_sigma_matched", "mixed": "k20mixed_sigma_matched_disjoint"}
PAIRS = [("bottom", "sigmamax"), ("bottom", "sigmatop"), ("sigmamax", "sigmatop"),
         ("bottom", "ch4"), ("sigmamax", "ch4"),
         ("bottom", "deep"), ("bottom", "mixed")]


def find(pref, tau):
    return sorted(SC.glob(f"{TAG}_{SCORE[pref]}_nm{tau}_val_edit_strict_a*.jsonl"))[-1]


rows = []
for tau in ("71.5", "136.0"):
    cache = {k: load(find(k, tau)) for k in SCORE}
    for a, b in PAIRS:
        qs = sorted(set(cache[a]) & set(cache[b]))
        d = np.array([cache[a][q]["f1"] - cache[b][q]["f1"] for q in qs], dtype=float)
        rng = np.random.default_rng(2025); m = len(qs)
        boot = np.array([d[(i := rng.integers(0, m, m))].mean() for _ in range(5000)])
        pt = 100 * d.mean(); lo = 100 * np.percentile(boot, 2.5); hi = 100 * np.percentile(boot, 97.5)
        p = float((boot <= 0).mean())
        rows.append([TAG, tau, a, b, f"{pt:+.4f}", f"{lo:+.4f}", f"{hi:+.4f}",
                     "<1e-4" if p < 1e-4 else f"{p:.4f}", m, "existing scores"])
        print(f"{tau:6s} {a:9s} - {b:9s} {pt:+.3f} [{lo:+.3f},{hi:+.3f}] p={p:.4f}")

with (OUT / "t_paired_highsigma.tsv").open("w", encoding="utf-8") as f:
    f.write("model_key\ttau\tcond_a\tcond_b\tdiff\tci_lo\tci_hi\tp\tn_query\tnote\n")
    for r in rows:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# E3a: Qwen2.5-7B-Instruct val 545；配对自助 B=5000，seed=2025；单侧 p=P(diff<=0)；"
            "前 10 行为 E3a（已有分数），后 4 行为 E3b 生成后的补充对比\n")
print("rows", len(rows))
