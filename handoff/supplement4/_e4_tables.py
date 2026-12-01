"""E4：t_concentrated（条件汇总）与 t_paired_2x2（配对差值）。"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, "/root/autodl-tmp/my_paper_project/handoff/supplement")
from _common import load, SC

ROOT = Path("/root/autodl-tmp/my_paper_project")
P, TAB = ROOT / "ch4/results/probes", ROOT / "handoff/supplement4/tables"
TAG = "qwen25_7b_inst"
base = load(SC / f"{TAG}_val_rag_strict_a0.0.jsonl")
bottom = json.loads((P / f"{TAG}_k20_bottom.json").read_text())
bheads = set(map(tuple, bottom["heads"]))
deep = json.loads((P / f"{TAG}_k20_deep_sigma_matched.json").read_text())
dheads = set(map(tuple, deep["heads"]))
auc = np.array(json.loads((P / f"{TAG}.json").read_text())["auc_matrix"])
T = np.array(sorted(bottom["sigmas"].values(), reverse=True))
sel = json.loads((ROOT / "handoff/supplement4/_cache/e4_selection.json").read_text())


def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def get(pref, tau):
    f = sorted(SC.glob(f"{TAG}_{pref}_nm{tau}_val_edit_strict_a*.jsonl"))[-1]
    d = load(f); qs = sorted(set(base) & set(d))
    pt = 100 * np.mean([d[q]["f1"] - base[q]["f1"] for q in qs])
    rng = np.random.default_rng(2025); m = len(qs)
    arr = np.array([d[q]["f1"] - base[q]["f1"] for q in qs])
    boot = np.array([arr[(i := rng.integers(0, m, m))].mean() for _ in range(5000)])
    return dict(f=f, d=d, diff=pt, lo=100 * np.percentile(boot, 2.5), hi=100 * np.percentile(boot, 97.5),
                p=float((boot <= 0).mean()), n=m, alpha=float(f.stem.split("_a")[-1]))


rows = []
for cond, probe, spref in [("deep_concentrated", "k20_deep_concentrated", "k20deep_concentrated"),
                           ("cross_concentrated", "k20_cross_concentrated", "k20cross_concentrated")]:
    b = json.loads((P / f"{TAG}_{probe}.json").read_text())
    heads = [tuple(x) for x in b["heads"]]
    sig = np.array([b["sigmas"][f"{l},{h}"] for l, h in heads])
    prof = np.sort(sig)[::-1]
    layers = sorted(set(l for l, _ in heads))
    for tau in ("71.5", "136.0"):
        r = get(spref, tau)
        rows.append([TAG, tau, cond, f"{r['diff']:.4f}", f"{r['lo']:.4f}", f"{r['hi']:.4f}",
                     r["n"], len(heads), f"{r['alpha']:.4f}", f"{sig.sum():.4f}", f"{sig.mean():.4f}",
                     f"{gini(sig):.4f}", f"{spearmanr(prof, T).statistic:.4f}",
                     f"{np.abs(prof - T).max():.4f}", f"{np.mean([auc[l][h] for l, h in heads]):.4f}",
                     min(layers), max(layers), len(layers),
                     len(set(heads) & bheads), len(set(heads) & dheads), "new"])
        print(f"{cond:20s} {tau:6s} {r['diff']:+.2f} [{r['lo']:+.2f},{r['hi']:+.2f}] alpha={r['alpha']:.3f}")

with (TAB / "t_concentrated.tsv").open("w", encoding="utf-8") as f:
    f.write("model_key\ttau\tcondition\tdelta_f1\tci_lo\tci_hi\tn_query\tk\talpha\tsum_sigma\t"
            "sigma_mean\tsigma_gini\tprofile_spearman\tmax_abs_dev\thead_auc_mean\tlayer_min\t"
            "layer_max\tn_distinct_layers\toverlap_with_bottom\toverlap_with_deep_uniform\tnote\n")
    for x in rows:
        f.write("\t".join(str(v) for v in x) + "\n")
    f.write("# E4a/E4b: Qwen2.5-7B-Instruct val 545；T=bottom 的 20 个 σ 降序；"
            "sigma_gini 为 20 个头 σ 的基尼；profile_spearman 为实际 σ 降序与 T 的秩相关；"
            "E4c（跨层×均匀）经 E4.0 判不可行，未生成\n")

# 配对
PAIRS = [("deep_concentrated", "k20deep_concentrated", "deep_sigma_matched", "k20deep_sigma_matched"),
         ("cross_concentrated", "k20cross_concentrated", "bottom", "k20bottom"),
         ("deep_concentrated", "k20deep_concentrated", "bottom", "k20bottom"),
         ("cross_concentrated", "k20cross_concentrated", "deep_sigma_matched", "k20deep_sigma_matched")]
prow = []
for tau in ("71.5", "136.0"):
    cache = {}
    for name, pref in [(a, pa) for a, pa, _, _ in PAIRS] + [(b, pb) for _, _, b, pb in PAIRS]:
        cache[name] = get(pref, tau)["d"]
    for a, pa, b, pb in PAIRS:
        qs = sorted(set(cache[a]) & set(cache[b]))
        d = np.array([cache[a][q]["f1"] - cache[b][q]["f1"] for q in qs])
        rng = np.random.default_rng(2025); m = len(qs)
        boot = np.array([d[(i := rng.integers(0, m, m))].mean() for _ in range(5000)])
        pt = 100 * d.mean(); lo = 100 * np.percentile(boot, 2.5); hi = 100 * np.percentile(boot, 97.5)
        p = float((boot <= 0).mean())
        prow.append([TAG, tau, a, b, f"{pt:+.4f}", f"{lo:+.4f}", f"{hi:+.4f}",
                     "<1e-4" if p < 1e-4 else f"{p:.4f}", m, "existing" if a == "bottom" and b == "bottom" else "new/derived"])
        print(f"{tau} {a:20s} - {b:20s} {pt:+.2f} [{lo:+.2f},{hi:+.2f}] p={p:.4f}")
with (TAB / "t_paired_2x2.tsv").open("w", encoding="utf-8") as f:
    f.write("model_key\ttau\tcond_a\tcond_b\tdiff\tci_lo\tci_hi\tp\tn_query\tnote\n")
    for x in prow:
        f.write("\t".join(str(v) for v in x) + "\n")
    f.write("# E4e: 2×2 配对差值，B=5000，查询级配对，seed=2025；"
            "cross_uniform 未生成（E4.0 判不可行）\n")
print("rows", len(rows), len(prow))
