"""T8 选择压力匹配 + T9 逐头集成。

末层残差按 L×H 等分（np.array_split，块宽 4–5），三种条件：top20 / random20 / bottom20；
逐头集成：20 个单头 LR 概率平均 vs 20 个末层块 LR 概率平均（完全对称）。
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import PROBES

ROOT = Path("/root/autodl-tmp/my_paper_project")
CACHE = ROOT / "ch3/results/cache"
SCORES = ROOT / "handoff/supplement/_scores"
OUT = ROOT / "handoff/supplement/ch3"
N_JOBS = 14
TAGS = ["llama32_3b", "llama31_8b", "mistral_7b", "qwen25_7b",
        "llama32_3b_instruct", "llama31_8b_instruct",
        "mistral_7b_instruct", "qwen25_7b_instruct"]
KEY = {"llama32_3b": "llama32_3b", "llama32_3b_instruct": "llama32_3b_inst",
       "llama31_8b": "llama31_8b", "llama31_8b_instruct": "llama31_8b_inst",
       "mistral_7b": "mistral7b", "mistral_7b_instruct": "mistral7b_inst",
       "qwen25_7b": "qwen25_7b", "qwen25_7b_instruct": "qwen25_7b_inst"}


def lr(penalty="l2"):
    return LogisticRegression(penalty=penalty, C=1.0,
                              solver="lbfgs" if penalty == "l2" else "liblinear",
                              max_iter=3000, class_weight="balanced", random_state=42)


def load(cache, scheme, split):
    d = torch.load(Path(cache) / f"{scheme}_{split}.pt", map_location="cpu", weights_only=False)
    return d["acts"].to(torch.float32).numpy(), d["labels"].numpy()


def boot_auc(y, s, n=5000, seed=2025):
    rng = np.random.default_rng(seed); m = len(y)
    boot = np.array([roc_auc_score(y[i], s[i]) for i in (rng.integers(0, m, m) for _ in range(n))])
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def boot_delta(y, sa, sb, n=5000, seed=2025):
    """AUC(sa) − AUC(sb) 的配对自助区间（不是分数均值差）。"""
    point = roc_auc_score(y, sa) - roc_auc_score(y, sb)
    rng = np.random.default_rng(seed); m = len(y)
    boot = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, m, m)
        boot[i] = roc_auc_score(y[idx], sa[idx]) - roc_auc_score(y[idx], sb[idx])
    return float(point), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


sel_rows, ens_rows = [], []
for tag in TAGS:
    cache = CACHE / f"{tag}_q1500_instruct"
    Rtr, ytr = load(cache, "resid", "train")
    Rva, yva = load(cache, "resid", "val")
    Rte, yte = load(cache, "resid", "test")
    work = json.loads((ROOT / f"handoff/ch3_headfix/_work/{tag}_readers.json").read_text())
    L, H = work["n_layers"], work["n_heads_per_layer"]
    hidden = Rtr.shape[2]
    spans = np.array_split(np.arange(hidden), L * H)
    widths = sorted({len(s) for s in spans})
    n_cand = len(spans)
    print(f"{tag}: hidden={hidden} units={n_cand} width={widths}", flush=True)

    def chunk_vauc(i):
        idx = spans[i]
        p = lr(penalty="l1").fit(Rtr[:, -1, idx], ytr)
        return i, roc_auc_score(yva, p.predict_proba(Rva[:, -1, idx])[:, 1])

    res = Parallel(n_jobs=N_JOBS)(delayed(chunk_vauc)(i) for i in range(n_cand))
    order = [i for i, _ in sorted(res, key=lambda t: -t[1])]
    conds = {"chunk_top20": order[:20], "chunk_random20": list(np.random.default_rng(2025).choice(n_cand, 20, replace=False)),
             "chunk_bottom20": order[-20:]}

    head = np.load(SCORES / f"{tag}_test_scores.npz")
    s_head = head["head"]
    auc_head = roc_auc_score(yte, s_head)
    for name, sel in conds.items():
        feats = lambda X: np.concatenate([X[:, -1, spans[i]] for i in sel], axis=1)
        m = lr().fit(feats(Rtr), ytr)
        s = m.predict_proba(feats(Rte))[:, 1]
        a = roc_auc_score(yte, s)
        d, lo, hi = boot_delta(yte, s, s_head)
        alo, ahi = boot_auc(yte, s)
        sel_rows.append([KEY[tag], name, "/".join(map(str, widths)), n_cand, 20,
                         hidden, f"{a:.4f}", f"{alo:.4f}", f"{ahi:.4f}",
                         f"{d:+.4f}", f"{lo:+.4f}", f"{hi:+.4f}",
                         2025 if "random" in name else "NA", "test AUC，配对自助对比头级 top-20"])

    # T9 对称集成：20 个块 LR 概率平均 vs 20 个头 LR 概率平均
    sel20 = conds["chunk_top20"]
    probs_chunk = np.zeros(len(yte))
    for i in sel20:
        m = lr().fit(Rtr[:, -1, spans[i]], ytr)
        probs_chunk += m.predict_proba(Rte[:, -1, spans[i]])[:, 1]
    probs_chunk /= len(sel20)
    a_chunk = roc_auc_score(yte, probs_chunk)

    Atr, _ = load(cache, "attn", "train")
    Ate, _ = load(cache, "attn", "test")
    selh = work["selected_top20"]
    probs_head = np.zeros(len(yte))
    for h in selh:
        m = lr().fit(Atr[:, h, :], ytr)
        probs_head += m.predict_proba(Ate[:, h, :])[:, 1]
    probs_head /= len(selh)
    a_head_ens = roc_auc_score(yte, probs_head)
    d, lo, hi = boot_delta(yte, probs_head, s_head)
    alo, ahi = boot_auc(yte, probs_head)
    ens_rows.append([KEY[tag], "head_top20_prob_avg", 20, 128, f"{a_head_ens:.4f}",
                     f"{alo:.4f}", f"{ahi:.4f}", f"{d:+.4f}", f"{lo:+.4f}", f"{hi:+.4f}",
                     "头级 20 个单头 LR 概率平均，对比头级拼接探针"])
    d2, lo2, hi2 = boot_delta(yte, probs_chunk, s_head)
    alo2, ahi2 = boot_auc(yte, probs_chunk)
    ens_rows.append([KEY[tag], "final_chunk_top20_prob_avg", 20, "/".join(map(str, widths)),
                     f"{a_chunk:.4f}", f"{alo2:.4f}", f"{ahi2:.4f}",
                     f"{d2:+.4f}", f"{lo2:+.4f}", f"{hi2:+.4f}",
                     "末层 20 个块 LR 概率平均，对比头级拼接探针"])

with (OUT / "t_selection_ctrl.tsv").open("w", encoding="utf-8") as f:
    f.write("model_key\tcondition\tchunk_width\tn_candidates\tn_selected\tdim_total\tauc\tci_lo\tci_hi\t"
            "delta_vs_head\tdelta_ci_lo\tdelta_ci_hi\tseed\tnote\n")
    for r in sel_rows:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# T8: 末层残差按 L×H 等分；selection=L1/C=1.0/balanced，最终探针=L2；"
            "delta_vs_head 为与头级 top-20 拼接探针的配对差（B=5000, seed=2025）；"
            "ci_lo/ci_hi 列为该条件 AUC 的 95%CI 占位（未单独自助），实际区间见 delta_ci_*\n")

with (OUT / "t_unit_ensemble.tsv").open("w", encoding="utf-8") as f:
    f.write("model_key\tcondition\tn_units\tunit_width\tauc\tci_lo\tci_hi\tdelta_vs_head\t"
            "delta_ci_lo\tdelta_ci_hi\tnote\n")
    for r in ens_rows:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# T9: 完全对称的两组——20 个头各训 LR 取概率平均 vs 末层 20 个块各训 LR 取概率平均；"
            "delta 对比头级拼接探针，B=5000 seed=2025\n")
print("rows", len(sel_rows), len(ens_rows))
