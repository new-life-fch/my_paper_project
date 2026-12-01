"""生成 supplement2 的三张表。"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, str(Path("/root/autodl-tmp/my_paper_project/handoff/supplement")))
from _common import load, paired, SC

ROOT = Path("/root/autodl-tmp/my_paper_project")
HERE = ROOT / "handoff/supplement2"
TAB = HERE / "tables"
P = ROOT / "ch4/results/probes"
TAG = "qwen25_7b_inst"
base = load(SC / f"{TAG}_val_rag_strict_a0.0.jsonl")


def meta(probe_key, tag=TAG):
    b = json.loads((P / f"{tag}_{probe_key}.json").read_text())
    sig = list(b["sigmas"].values())
    heads = [tuple(h) for h in b["heads"]]
    L = 28 if "qwen" in tag else 32
    H = 28 if "qwen" in tag else 32
    auc = np.array(json.loads((P / f"{tag}.json").read_text())["auc_matrix"])
    a = np.array([auc[l][h] for l, h in heads])
    return dict(K=len(heads), sum_sigma=float(sum(sig)), sigma_mean=float(np.mean(sig)),
                auc_mean=float(a.mean()), auc_min=float(a.min()), auc_max=float(a.max()),
                layer_min=int(min(l for l, _ in heads)), layer_max=int(max(l for l, _ in heads)),
                depth=float(np.mean([l / (L - 1) for l, _ in heads])), heads=heads)


def find(tag, prefix, tau):
    hits = sorted(SC.glob(f"{tag}_{prefix}_nm{tau}_val_edit_strict_a*.jsonl"))
    return hits[-1] if hits else None


# ---------- E1 ----------
bottom_heads = set(meta("k20_bottom")["heads"])
rows = []
for cond, pref, probe in [("sigma_max_among_high_auc", "k20sigmamax", "k20_sigmamax"),
                          ("sigma_top20", "k20sigmatop", "k20_sigmatop")]:
    for tau in ("71.5", "136.0"):
        f = find(TAG, pref, tau)
        if not f:
            print("missing", cond, tau); continue
        d = paired(base, load(f))
        m = meta(probe)
        alpha = float(f.stem.split("_a")[-1])
        ov = len(set(m["heads"]) & bottom_heads)
        rows.append([TAG, tau, cond, f"{d['diff']:.4f}", f"{d['ci_lo']:.4f}", f"{d['ci_hi']:.4f}",
                     d["n"], m["K"], f"{alpha:.4f}", f"{m['sum_sigma']:.4f}", f"{m['sigma_mean']:.4f}",
                     f"{m['auc_mean']:.4f}", f"{m['auc_min']:.4f}", f"{m['auc_max']:.4f}",
                     m["layer_min"], m["layer_max"], f"{m['depth']:.4f}", ov, "new"])
with (TAB / "t_sigma_ctrl.tsv").open("w", encoding="utf-8") as f:
    f.write("model_key\ttau\tcondition\tdelta_f1\tci_lo\tci_hi\tn_query\tk\talpha\tsum_sigma\tsigma_mean\t"
            "head_auc_mean\thead_auc_min\thead_auc_max\tlayer_min\tlayer_max\trel_depth_mean\t"
            "overlap_with_bottom\tnote\n")
    for r in rows:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# E1: Qwen2.5-7B-Instruct val 545；E1a=高AUC池(>中位数)内按σ降序前20，E1b=全体按σ降序前20；"
            "alpha=total_norm/sum_sigma；overlap_with_bottom=与bottom_heads的交集\n")
print("t_sigma_ctrl", len(rows))

# ---------- E2 ----------
T8 = "llama31_8b_inst"
base8 = load(SC / f"{T8}_val_rag_strict_a0.0.jsonl")
rows8 = []
for cond, pref, probe in [("bottom_heads_8b", "k20bottom", "k20_bottom"),
                          ("random_early_heads_8b", "k20randearly", "k20_randearly"),
                          ("ch4_heads", "k20ch4", "k20_ch4"),
                          ("ch3_heads", "k20ch3", "k20_ch3"),
                          ("random_heads", "k20rand", "k20_rand")]:
    hits = sorted(SC.glob(f"{T8}_{pref}_a4nat_val_edit_strict_a*.jsonl"))
    if not hits:
        print("missing 8b", cond); continue
    d = paired(base8, load(hits[-1]))
    m = meta(probe, tag=T8)
    rows8.append([T8, "alpha4", cond, f"{d['diff']:.4f}", f"{d['ci_lo']:.4f}", f"{d['ci_hi']:.4f}",
                  4.0, f"{4*m['sum_sigma']:.2f}", f"{m['sum_sigma']:.4f}", f"{m['sigma_mean']:.4f}",
                  f"{m['auc_mean']:.4f}", m["layer_min"], m["layer_max"],
                  "new" if "8b" in cond else "existing"])
with (TAB / "t_8b_extra.tsv").open("w", encoding="utf-8") as f:
    f.write("model_key\tnorm_label\tcondition\tdelta_f1\tci_lo\tci_hi\talpha\ttotal_norm\tsum_sigma\t"
            "sigma_mean\thead_auc_mean\tlayer_min\tlayer_max\tnote\n")
    for r in rows8:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# E2: Llama-3.1-8B-Instruct val 545，alpha=4（总范数约18）；"
            "bottom/randearly 为本轮新生成，其余三条件沿自然档已有分数\n")
print("t_8b_extra", len(rows8))

# ---------- sigma vs effect (Qwen 9 条件) ----------
OLD = [("ch4_heads", "k20ch4", "k20_ch4"), ("ch3_heads", "k20ch3", "k20_ch3"),
       ("random_heads", "k20rand", "k20_rand"), ("bottom_heads", "k20bottom", "k20_bottom"),
       ("random_early_heads", "k20randearly", "k20_randearly"),
       ("ch4_heads_random_dir", "k20ch4rdir", "k20_ch4_rdir"),
       ("random_heads_random_dir", "k20randrdir", "k20_rand_rdir")]
NEW = [("sigma_max_among_high_auc", "k20sigmamax", "k20_sigmamax"),
       ("sigma_top20", "k20sigmatop", "k20_sigmatop")]
rows9 = []
for tau in ("71.5", "136.0"):
    for cond, pref, probe in OLD + NEW:
        f = find(TAG, pref, tau)
        if not f: continue
        d = paired(base, load(f))
        m = meta(probe)
        rows9.append([tau, cond, f"{m['sum_sigma']:.4f}", f"{m['sigma_mean']:.4f}",
                      f"{m['auc_mean']:.4f}", f"{d['diff']:.4f}",
                      "new" if cond.startswith("sigma") else "existing"])
with (TAB / "t_sigma_vs_effect.tsv").open("w", encoding="utf-8") as f:
    f.write("tau\tcondition\tsum_sigma\tsigma_mean\thead_auc_mean\tdelta_f1\tnote\n")
    for r in rows9:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# 9 个条件（7 已有 + 2 新）× 2 档；仅描述性，条件间头有重叠，不作独立样本\n")
for tau in ("71.5", "136.0"):
    v = [r for r in rows9 if r[0] == tau]
    rho = spearmanr([float(r[2]) for r in v], [float(r[5]) for r in v]).statistic
    print(f"spearman(tau={tau}) = {rho:.4f}  n={len(v)}")
