"""T13：FiQA 补齐（最佳残差层、划分规模、BM25 构造参数、头级−末层 CI）。"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import paired

ROOT = Path("/root/autodl-tmp/my_paper_project")
CACHE = ROOT / "ch3/results/cache/llama32_3b_fiqa_bm25_q1500_instruct"
OUT = ROOT / "handoff/supplement/ch3"


def lr(penalty="l2"):
    return LogisticRegression(penalty=penalty, C=1.0,
                              solver="lbfgs" if penalty == "l2" else "liblinear",
                              max_iter=3000, class_weight="balanced", random_state=42)


def load(scheme, split):
    d = torch.load(CACHE / f"{scheme}_{split}.pt", map_location="cpu", weights_only=False)
    return d["acts"].to(torch.float32).numpy(), d["labels"].numpy()


Rtr, ytr = load("resid", "train")
Rva, yva = load("resid", "val")
Rte, yte = load("resid", "test")
Atr, _ = load("attn", "train")
Ava, _ = load("attn", "val")
Ate, _ = load("attn", "test")
meta = json.loads((CACHE / "meta.json").read_text())
print("splits", len(ytr), len(yva), len(yte), "pos", int(ytr.sum()), int(yva.sum()), int(yte.sum()))


def layer_val(li):
    m = make_pipeline(StandardScaler(), lr()).fit(Rtr[:, li, :], ytr)
    return roc_auc_score(yva, m.predict_proba(Rva[:, li, :])[:, 1])


va = np.array(Parallel(n_jobs=8)(delayed(layer_val)(li) for li in range(Rtr.shape[1])))
bl = int(np.argmax(va))
m_fin = make_pipeline(StandardScaler(), lr()).fit(Rtr[:, -1, :], ytr)
m_bes = make_pipeline(StandardScaler(), lr()).fit(Rtr[:, bl, :], ytr)
s_fin = m_fin.predict_proba(Rte[:, -1, :])[:, 1]
s_bes = m_bes.predict_proba(Rte[:, bl, :])[:, 1]


def hauc(h):
    p = lr("l1").fit(Atr[:, h, :], ytr)
    return roc_auc_score(yva, p.predict_proba(Ava[:, h, :])[:, 1])


hva = np.array(Parallel(n_jobs=10)(delayed(hauc)(h) for h in range(Atr.shape[1])))
sel = np.argsort(hva)[::-1][:20]
feats = lambda X: np.concatenate([X[:, h, :] for h in sel], axis=1)
m_att = lr().fit(feats(Atr), ytr)
s_att = m_att.predict_proba(feats(Ate))[:, 1]

j = torch.load(CACHE.parent / "llama32_3b_fiqa_bm25_q1500_judge/judge_test.pt", map_location="cpu", weights_only=False)
s_j = j["scores"].numpy()

rows = []
for name, s in (("zeroshot", s_j), ("final", s_fin), ("best_resid", s_bes), ("head", s_att)):
    a = roc_auc_score(yte, s)
    rng = np.random.default_rng(2025); m = len(yte)
    boot = np.array([roc_auc_score(yte[i], s[i]) for i in (rng.integers(0, m, m) for _ in range(2000))])
    rows.append([name, f"{a:.4f}", f"{np.percentile(boot,2.5):.4f}", f"{np.percentile(boot,97.5):.4f}",
                 len(yte), int(yte.sum()), int((1 - yte).sum()), f"best_layer={bl}" if name == "best_resid" else "NA"])
    print(name, round(a, 4))

# 头级 − 末层 的配对 CI（bootstrap over queries on AUC difference）
sa = np.stack([s_att, s_fin], 1)
rng = np.random.default_rng(2025); m = len(yte)
boot = np.array([roc_auc_score(yte[i], sa[i, 0]) - roc_auc_score(yte[i], sa[i, 1]) for i in (rng.integers(0, m, m) for _ in range(5000))])
pt = roc_auc_score(yte, s_att) - roc_auc_score(yte, s_fin)
print(f"head-final = {pt:+.4f} [{np.percentile(boot,2.5):+.4f},{np.percentile(boot,97.5):+.4f}], p={(boot<=0).mean():.4g}")
rows.append(["head_minus_final", f"{pt:.4f}", f"{np.percentile(boot,2.5):.4f}", f"{np.percentile(boot,97.5):.4f}",
             len(yte), int(yte.sum()), int((1 - yte).sum()), f"p={(boot<=0).mean():.4g}"])

with (OUT / "t_fiqa_full.tsv").open("w", encoding="utf-8") as f:
    f.write("reader\tauc\tci_lo\tci_hi\tn_query\tn_pos\tn_neg\tnote\n")
    for r in rows:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# T13: FiQA-BM25 in-domain，train/val/test = "
            f"{len(ytr)}/{len(yva)}/{len(yte)}，best_resid 由 val 选层；CI 为 2000 次查询自助，"
            "head_minus_final 行为差值（5000 次）；BM25 参数见 note 与 open_questions\n")
print("saved")
