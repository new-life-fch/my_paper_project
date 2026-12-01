"""E4d：位移集中度指标 + σ–层号相关。"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, pearsonr
sys.path.insert(0, "/root/autodl-tmp/my_paper_project/handoff/supplement")
from _common import load, SC

ROOT = Path("/root/autodl-tmp/my_paper_project")
P = ROOT / "ch4/results/probes"
TAB = ROOT / "handoff/supplement4/tables"
CACHE = ROOT / "handoff/supplement4/_cache"
TAG = "qwen25_7b_inst"
base = load(SC / f"{TAG}_val_rag_strict_a0.0.jsonl")

CONDS = [("random_early_heads", "k20_randearly", "k20randearly"),
         ("random_heads", "k20_rand", "k20rand"),
         ("ch3_heads", "k20_ch3", "k20ch3"),
         ("ch4_heads", "k20_ch4", "k20ch4"),
         ("deep_sigma_matched", "k20_deep_sigma_matched", "k20deep_sigma_matched"),
         ("bottom_heads", "k20_bottom", "k20bottom"),
         ("sigma_max_among_high_auc", "k20_sigmamax", "k20sigmamax"),
         ("sigma_top20", "k20_sigmatop", "k20sigmatop"),
         ("mixed_sigma_matched_disjoint", "k20_mixed_sigma_matched_disjoint", "k20mixed_sigma_matched_disjoint"),
         ("deep_concentrated", "k20_deep_concentrated", "k20deep_concentrated"),
         ("cross_concentrated", "k20_cross_concentrated", "k20cross_concentrated")]


def gini(x):
    x = np.sort(np.asarray(x, float)); n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


rows = []
for tau in ("71.5", "136.0"):
    for cond, probe, pref in CONDS:
        f = sorted(SC.glob(f"{TAG}_{pref}_nm{tau}_val_edit_strict_a*.jsonl"))[-1]
        d = load(f); qs = sorted(set(base) & set(d))
        df1 = 100 * np.mean([d[q]["f1"] - base[q]["f1"] for q in qs])
        b = json.loads((P / f"{TAG}_{probe}.json").read_text())
        sig = np.array(list(b["sigmas"].values()))
        alpha = float(f.stem.split("_a")[-1])
        disp = alpha * sig
        rows.append([tau, cond, f"{sig.sum():.4f}", f"{gini(disp):.4f}",
                     f"{disp.max()/disp.sum():.4f}", f"{np.sort(disp)[-3:].sum()/disp.sum():.4f}",
                     f"{df1:.4f}", "existing" if cond not in ("deep_concentrated", "cross_concentrated") else "new"])
with (TAB / "t_concentration_metric.tsv").open("w", encoding="utf-8") as f:
    f.write("tau\tcondition\tsum_sigma\tgini_alpha_sigma\ttop1_share\ttop3_share\tdelta_f1\tnote\n")
    for r in rows:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# E4d: 位移 d_h=α·σ_h 的基尼/头部占比；α 取实际生成文件名中的反解值；"
            "top1/top3 share 为最大 1/3 个位移占总注入范数的比例\n")
for tau in ("71.5", "136.0"):
    v = [r for r in rows if r[0] == tau]
    g = [float(r[3]) for r in v]; t1 = [float(r[4]) for r in v]; y = [float(r[6]) for r in v]
    print(f"tau={tau} n={len(v)} spearman(gini,dF1)={spearmanr(g,y).statistic:+.4f} "
          f"spearman(top1,dF1)={spearmanr(t1,y).statistic:+.4f}")

# σ–层号相关（8 模型）
corr_rows = []
for tag in ["llama32_3b", "llama32_3b_inst", "llama31_8b", "llama31_8b_inst",
            "mistral_7b", "mistral_7b_inst", "qwen25_7b", "qwen25_7b_inst"]:
    S = np.load(CACHE / f"{tag}_sigma.npy")
    L, H = S.shape
    lay = np.repeat(np.arange(L), H); sig = S.reshape(-1)
    pr = float(pearsonr(lay, sig).statistic); sr = float(spearmanr(lay, sig).statistic)
    med = [float(np.median(S[l])) for l in range(L)]
    spread = [float(np.std(S[l])) for l in range(L)]
    corr_rows.append([tag, f"{pr:.4f}", f"{sr:.4f}", f"{med[0]:.4f}", f"{med[-1]:.4f}",
                      f"{max(med):.4f}", f"{max(spread):.4f}", "NA"])
with (TAB / "t_sigma_layer_corr.tsv").open("w", encoding="utf-8") as f:
    f.write("model_key\tpearson_layer_sigma\tspearman_layer_sigma\tmedian_sigma_L0\t"
            "median_sigma_last\tmax_layer_median_sigma\tmax_layer_sigma_std\tnote\n")
    for r in corr_rows:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# E4d: 8 模型全部头（层号 vs σ）的 Pearson/Spearman；σ 为逐头 com 方向投影标准差\n")
print("saved")
