"""T3：第三章补两组对比（head−judge、head−bestres），复用既有探针口径。

不重训调参：top-20 头直接取 handoff/ch3_headfix/_work 中已选定的集合；
final / best_resid / attn 三个读出器按 significance.py 完全相同的超参确定性复算一次，
用于拿到逐查询测试分数（原脚本未保存分数）。
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("/root/autodl-tmp/my_paper_project")
CACHE = ROOT / "ch3/results/cache"
WORK = ROOT / "handoff/ch3_headfix/_work"
OUT = ROOT / "handoff/supplement/ch3"
OUT.mkdir(parents=True, exist_ok=True)
SCORE = ROOT / "handoff/supplement/_scores"
SCORE.mkdir(exist_ok=True)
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
    return d["acts"].to(torch.float32).numpy(), d["labels"].numpy(), d.get("query_ids")


def scores_for(tag):
    p = SCORE / f"{tag}_test_scores.npz"
    if p.exists():
        d = np.load(p)
        return {k: d[k] for k in d.files}
    cache = CACHE / f"{tag}_q1500_instruct"
    jcache = CACHE / f"{tag}_q1500_judge"
    Rtr, ytr, _ = load(cache, "resid", "train")
    Rva, yva, _ = load(cache, "resid", "val")
    Rte, yte, qte = load(cache, "resid", "test")
    Atr, _, _ = load(cache, "attn", "train")
    Ate, _, _ = load(cache, "attn", "test")
    work = json.loads((WORK / f"{tag}_readers.json").read_text())
    sel = work["selected_top20"]

    def layer_val(li):
        m = make_pipeline(StandardScaler(), lr()).fit(Rtr[:, li, :], ytr)
        return roc_auc_score(yva, m.predict_proba(Rva[:, li, :])[:, 1])

    va = np.array(Parallel(n_jobs=min(N_JOBS, 8))(delayed(layer_val)(li) for li in range(Rtr.shape[1])))
    bl = int(np.argmax(va))
    m_fin = make_pipeline(StandardScaler(), lr()).fit(Rtr[:, -1, :], ytr)
    m_bes = make_pipeline(StandardScaler(), lr()).fit(Rtr[:, bl, :], ytr)
    feats = lambda X: np.concatenate([X[:, h, :] for h in sel], axis=1)
    m_att = lr().fit(feats(Atr), ytr)

    out = {
        "final": m_fin.predict_proba(Rte[:, -1, :])[:, 1],
        "bestres": m_bes.predict_proba(Rte[:, bl, :])[:, 1],
        "head": m_att.predict_proba(feats(Ate))[:, 1],
        "y": yte, "q": qte.numpy(), "best_layer": np.array([bl]),
        "judge": torch.load(jcache / "judge_test.pt", map_location="cpu", weights_only=False)["scores"].numpy(),
    }
    np.savez(p, **out)
    print(f"{tag}: bl={bl} auc judge={roc_auc_score(yte,out['judge']):.4f} "
          f"final={roc_auc_score(yte,out['final']):.4f} best={roc_auc_score(yte,out['bestres']):.4f} "
          f"head={roc_auc_score(yte,out['head']):.4f}", flush=True)
    return out


def boot_auc(y, s, idx_sets):
    return np.array([roc_auc_score(y[i], s[i]) for i in idx_sets])


def main():
    seed_seq = np.random.SeedSequence(42)
    children = seed_seq.spawn(8)
    rows = []
    for mi, tag in enumerate(TAGS):
        d = scores_for(tag)
        y, q = d["y"], d["q"]
        rng = np.random.default_rng(children[mi])
        uq = np.unique(q)
        idx_by = {u: np.where(q == u)[0] for u in uq}
        sets = [np.concatenate([idx_by[x] for x in rng.choice(uq, len(uq), replace=True)]) for _ in range(5000)]
        b = {k: boot_auc(y, d[k], sets) for k in ("judge", "final", "bestres", "head")}
        pairs = [("head_minus_final", "head", "final"), ("head_minus_bestres", "head", "bestres"),
                 ("head_minus_zeroshot", "head", "judge"), ("bestres_minus_final", "bestres", "final"),
                 ("bestres_minus_zeroshot", "bestres", "judge"), ("final_minus_zeroshot", "final", "judge")]
        for name, hi, lo in pairs:
            dd = b[hi] - b[lo]
            rows.append(dict(contrast=name, model=KEY[tag],
                             effect=float(roc_auc_score(y, d[hi]) - roc_auc_score(y, d[lo])),
                             ci_lo=float(np.percentile(dd, 2.5)), ci_hi=float(np.percentile(dd, 97.5)),
                             p=float((dd <= 0).mean())))
    # BH within each contrast family across 8 models
    from collections import defaultdict
    fam = defaultdict(list)
    for i, r in enumerate(rows):
        fam[r["contrast"]].append(i)
    for name, idxs in fam.items():
        ps = [rows[i]["p"] for i in idxs]
        m = len(ps)
        order = sorted(range(m), key=lambda i: ps[i])
        q = [0.0] * m
        prev = 1.0
        for rank, k in enumerate(reversed(order), start=1):
            j = m - rank + 1
            val = min(prev, ps[k] * m / j)
            q[k] = val; prev = val
        for k, i in enumerate(idxs):
            rows[i]["q"] = q[k]
    with (OUT / "t_contrasts6.tsv").open("w", encoding="utf-8") as f:
        f.write("contrast\tmodel_key\teffect\tci_lo\tci_hi\tp\tq\tpasses_bh\tnote\n")
        for r in rows:
            pb = int(r["ci_lo"] > 0 and r["q"] < 0.05)
            fp = lambda x: "<1e-4" if x < 1e-4 else f"{x:.4g}"
            f.write(f"{r['contrast']}\t{r['model']}\t{r['effect']:.4f}\t{r['ci_lo']:.4f}\t{r['ci_hi']:.4f}\t"
                    f"{fp(r['p'])}\t{fp(r['q'])}\t{pb}\tNA\n")
        f.write("# generated by handoff/supplement/_t3.py; test AUC, 查询聚类配对自助 B=5000, seed=42 spawn(8); "
                "BH 族 = 同一对比 × 8 模型；top-20 头复用 _work 已选集合\n")
    print("rows", len(rows))


if __name__ == "__main__":
    main()
