"""E5b 汇总表 + 配对 + 条件级相关。"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, "/root/autodl-tmp/my_paper_project/handoff/supplement")
from _common import load, SC

ROOT = Path("/root/autodl-tmp/my_paper_project")
P, TAB = ROOT / "ch4/results/probes", ROOT / "handoff/supplement5/tables"
TAG = "qwen25_7b_inst"
base = load(SC / f"{TAG}_val_rag_strict_a0.0.jsonl")


def stats(pref, tau):
    f = sorted(SC.glob(f"{TAG}_{pref}_nm{tau}_val_edit_strict_a*.jsonl"))[-1]
    d = load(f); qs = sorted(set(base) & set(d))
    arr = np.array([d[q]["f1"] - base[q]["f1"] for q in qs])
    rng = np.random.default_rng(2025); m = len(qs)
    boot = np.array([arr[(i := rng.integers(0, m, m))].mean() for _ in range(5000)])
    return dict(d=d, diff=100 * arr.mean(), lo=100 * np.percentile(boot, 2.5), hi=100 * np.percentile(boot, 97.5),
                p=float((boot <= 0).mean()), n=m, alpha=float(f.stem.split("_a")[-1]))


b = json.loads((P / f"{TAG}_k20_rank21_40.json").read_text())
heads = [tuple(x) for x in b["heads"]]
sig = np.array([b["sigmas"][f"{l},{h}"] for l, h in heads])
auc = np.array(json.loads((P / f"{TAG}.json").read_text())["auc_matrix"])
a = np.array([auc[l][h] for l, h in heads])
layers = sorted(set(l for l, _ in heads))
bottom = set(map(tuple, json.loads((P / f"{TAG}_k20_bottom.json").read_text())["heads"]))
summary = {r.split("\t")[0]: r.split("\t") for r in (TAB / "t_dir_quality_summary.tsv").read_text().split("\n")[1:] if r.strip()}
cos_mean = float(summary["rank21_40"][2]); d_mean = float(summary["rank21_40"][4])

rows = []
for tau in ("71.5", "136.0"):
    s = stats("k20rank21_40", tau)
    rows.append([TAG, tau, "rank21_40", f"{s['diff']:.4f}", f"{s['lo']:.4f}", f"{s['hi']:.4f}",
                 s["n"], 20, f"{s['alpha']:.4f}", f"{sig.sum():.4f}", f"{sig.mean():.4f}",
                 f"{a.mean():.4f}", f"{a.min():.4f}", f"{a.max():.4f}", min(layers), max(layers),
                 len(set(heads) & bottom), f"{cos_mean:.4f}", f"{d_mean:.4f}", "new"])
    print(f"rank21_40 {tau} dF1={s['diff']:+.2f} [{s['lo']:+.2f},{s['hi']:+.2f}] alpha={s['alpha']:.2f}")
with (TAB / "t_rank21.tsv").open("w", encoding="utf-8") as f:
    f.write("model_key\ttau\tcondition\tdelta_f1\tci_lo\tci_hi\tn_query\tk\talpha\tsum_sigma\t"
            "sigma_mean\thead_auc_mean\thead_auc_min\thead_auc_max\tlayer_min\tlayer_max\t"
            "overlap_with_bottom\tcos_mean\tcohen_d_mean\tnote\n")
    for r in rows:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# E5b: AUC 升序第 21–40 名；rank41_60 未生成（rank21_40 在 71.5 已为负，梯度假设被否证）\n")

pairs = [("rank21_40", "k20rank21_40", "bottom", "k20bottom"),
         ("rank21_40", "k20rank21_40", "ch4_heads", "k20ch4")]
prow = []
for tau in ("71.5", "136.0"):
    cache = {name: stats(pref, tau) for name, pref in [("rank21_40", "k20rank21_40"), ("bottom", "k20bottom"), ("ch4", "k20ch4")]}
    for a_, pa, b_, pb in pairs:
        ca = cache[a_]; cb = cache["ch4" if b_ == "ch4_heads" else b_]
        qs = sorted(set(ca["d"]) & set(cb["d"]))
        d = np.array([ca["d"][q]["f1"] - cb["d"][q]["f1"] for q in qs])
        rng = np.random.default_rng(2025); m = len(qs)
        boot = np.array([d[(i := rng.integers(0, m, m))].mean() for _ in range(5000)])
        pt = 100 * d.mean(); lo = 100 * np.percentile(boot, 2.5); hi = 100 * np.percentile(boot, 97.5)
        p = float((boot <= 0).mean())
        prow.append([TAG, tau, a_, b_, f"{pt:+.4f}", f"{lo:+.4f}", f"{hi:+.4f}",
                     "<1e-4" if p < 1e-4 else f"{p:.4f}", m, "new"])
        print(f"{tau} {a_} - {b_} {pt:+.2f} [{lo:+.2f},{hi:+.2f}] p={p:.4f}")
with (TAB / "t_paired_rank21.tsv").open("w", encoding="utf-8") as f:
    f.write("model_key\ttau\tcond_a\tcond_b\tdiff\tci_lo\tci_hi\tp\tn_query\tnote\n")
    for r in prow:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# E5b 配对：B=5000，查询级，seed=2025\n")

# 条件级相关（9 个条件）
rows9 = []
for r in (TAB / "t_dir_quality_summary.tsv").read_text().split("\n")[1:]:
    if not r.strip() or r.startswith("#"):
        continue
    c = r.split("\t")
    rows9.append(c)
print("conditions", len(rows9))
for tau, idx in (("71.5", 8), ("136.0", 9)):
    cos = [float(x[2]) for x in rows9]; dd = [float(x[4]) for x in rows9]; y = [float(x[idx]) for x in rows9]
    print(f"tau={tau}: spearman(cos,dF1)={spearmanr(cos,y).statistic:+.4f} "
          f"spearman(d',dF1)={spearmanr(dd,y).statistic:+.4f}")
