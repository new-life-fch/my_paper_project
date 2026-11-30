"""T4：配对差值与等价性判定（同一批查询、B=5000、seed=2025）。"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load, find, paired, SC

OUT = Path(__file__).resolve().parent / "ch4"
TAG = "qwen25_7b_inst"
base = load(SC / f"{TAG}_val_rag_strict_a0.0.jsonl")
CONDS = {
    "ch4_heads": "k20ch4", "ch3_heads": "k20ch3", "random_heads": "k20rand",
    "bottom_heads": "k20bottom", "random_early_heads": "k20randearly",
    "ch4_heads_random_dir": "k20ch4rdir", "random_heads_random_dir": "k20randrdir",
}
MARGIN = 0.5

pairs_rows, equiv_rows = [], []


def add(a, b, fa, fb, note=""):
    da, db = load(fa), load(fb)
    d = paired(da, db)
    fp = lambda x: "<1e-4" if x < 1e-4 else f"{x:.4g}"
    pairs_rows.append((TAG, tau, a, b, f"{d['diff']:.4f}", f"{d['ci_lo']:.4f}", f"{d['ci_hi']:.4f}",
                       fp(d["p"]), note))
    inside = int(d["ci_lo"] > -MARGIN and d["ci_hi"] < MARGIN)
    equiv_rows.append((TAG, tau, a, b, f"{d['diff']:.4f}", f"{d['ci_lo']:.4f}", f"{d['ci_hi']:.4f}",
                       MARGIN, inside, "CI 完全落在 ±0.5pp 内即判等价（CI 法）"))
    return d


for tau in ("71.5", "136.0"):
    files = {k: find(f"{TAG}_{v}_nm{tau}_val_edit_strict_a*.jsonl") for k, v in CONDS.items()}
    real = ["ch4_heads", "ch3_heads", "random_heads", "bottom_heads", "random_early_heads"]
    for i in range(len(real)):
        for j in range(i + 1, len(real)):
            if files[real[i]] and files[real[j]]:
                add(real[i], real[j], files[real[i]], files[real[j]], "target")
    if files["ch4_heads"] and files["ch4_heads_random_dir"]:
        add("ch4_heads", "ch4_heads_random_dir", files["ch4_heads"], files["ch4_heads_random_dir"], "direction")
    if files["random_heads"] and files["random_heads_random_dir"]:
        add("random_heads", "random_heads_random_dir", files["random_heads"], files["random_heads_random_dir"], "direction")

# 噪声档位：相邻两档的“效应”配对差（各档 edit−rag 的逐查询差再相减）
tau = "NA"
prev = None
for n in (1, 2, 3, 5, 9):
    e = find(f"{TAG}_sweep_n{n}_edit_strict_a*.jsonl")
    r = find(f"{TAG}_sweep_n{n}_rag_strict_a*.jsonl")
    if not e or not r:
        print("missing noise", n); continue
    de, dr = load(e), load(r)
    qs = sorted(set(de) & set(dr))
    delta_n = {q: de[q]["f1"] - dr[q]["f1"] for q in qs}
    if prev:
        q2 = sorted(set(prev[2]) & set(qs))
        d = np.array([delta_n[q] - prev[2][q] for q in q2], dtype=float)
        rng = np.random.default_rng(2025); m = len(q2)
        boot = np.array([d[(i := rng.integers(0, m, m))].mean() for _ in range(5000)])
        pt = 100 * d.mean(); lo = 100 * np.percentile(boot, 2.5); hi = 100 * np.percentile(boot, 97.5)
        pv = float((boot <= 0).mean())
        fp = lambda x: "<1e-4" if x < 1e-4 else f"{x:.4g}"
        pairs_rows.append((TAG, tau, f"noise_n{prev[0]}", f"noise_n{n}", f"{pt:.4f}",
                           f"{lo:.4f}", f"{hi:.4f}", fp(pv), "noise_level (effect diff)"))
        inside = int(lo > -MARGIN and hi < MARGIN)
        equiv_rows.append((TAG, tau, f"noise_n{prev[0]}", f"noise_n{n}", f"{pt:.4f}",
                           f"{lo:.4f}", f"{hi:.4f}", MARGIN, inside,
                           "CI 完全落在 ±0.5pp 内即判等价（CI 法）"))
    prev = (n, e, delta_n)


with (OUT / "t_paired_diff.tsv").open("w", encoding="utf-8") as f:
    f.write("model_key\ttau\tcond_a\tcond_b\tdiff\tci_lo\tci_hi\tp\tnote\n")
    for r in pairs_rows:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# T4: Qwen2.5-7B-Instruct val 545；同一批查询配对自助 B=5000, seed=2025；"
            "diff 单位百分点；noise 行 tau=NA、cond 为相邻段数档位\n")
with (OUT / "t_equiv.tsv").open("w", encoding="utf-8") as f:
    f.write("model_key\ttau\tcond_a\tcond_b\tdiff\tci_lo\tci_hi\tequiv_margin\tinside\trule\n")
    for r in equiv_rows:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# T4: 等价界 ±0.5 个百分点；inside=1 表示差值 95%CI 完全落在界内（可称等价），"
            "否则只能称未检出差异\n")
print(f"pairs={len(pairs_rows)} equiv={len(equiv_rows)}")
