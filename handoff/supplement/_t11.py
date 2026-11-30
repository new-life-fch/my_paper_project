"""T11 标签对照：同一批 ch4 数据/提示，依从性标签 vs 相关性替代标签。

说明：ch4 只有查询级依从性标签，没有段落级相关性标注；逐头激活只缓存最后一个 token，
无法构造"金标段 vs 干扰段"的位置级标签。按任务书的替代口径，用
"金标段是否排在检索首位（gold_slot==0）"作相关性代理标签，并明确标注为替代口径。
"""
import json, sys
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path("/root/autodl-tmp/my_paper_project")
D = ROOT / "ch4/data"
OUT = ROOT / "handoff/supplement/ch4"
N_JOBS = 14
TAG = "qwen25_7b_inst"
L, H = 28, 28

z = np.load(D / "acts" / TAG / "train.npz")
id2row = {int(q): i for i, q in enumerate(z["query_ids"])}
ctx = {}
for line in (D / "contexts_train.jsonl").read_text(encoding="utf-8").split("\n"):
    if line.strip():
        r = json.loads(line)
        ctx[int(r["query_id"])] = r
lab = [json.loads(l) for l in (D / "labels_train.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]
rows = [id2row[int(r["query_id"])] for r in lab if int(r["query_id"]) in id2row]
qids = [int(r["query_id"]) for r in lab if int(r["query_id"]) in id2row]
y_adh = np.array([r["y"] for r in lab if int(r["query_id"]) in id2row])
y_rel = np.array([1 if ctx[q].get("gold_slot", -1) == 0 else 0 for q in qids])
print("n", len(rows), "adherence pos", y_adh.mean(), "relevance-proxy pos", y_rel.mean())

# 80/20 按查询划分（两个标签共用同一划分）
rng = np.random.default_rng(2025)
uq = np.unique(qids)
val_q = set(rng.choice(uq, size=int(0.2 * len(uq)), replace=False))
is_val = np.array([q in val_q for q in qids])
tr, va = ~is_val, is_val


def lr():
    return LogisticRegression(penalty="l1", C=1.0, solver="liblinear", max_iter=3000,
                              class_weight="balanced", random_state=42)


X = z["head"][rows].reshape(len(rows), L * H, 128)


def rank(y, k):
    def f(h):
        p = lr().fit(X[tr, h, :], y[tr])
        return h, roc_auc_score(y[va], p.predict_proba(X[va, h, :])[:, 1])
    res = Parallel(n_jobs=N_JOBS)(delayed(f)(h) for h in range(L * H))
    auc = np.zeros(L * H)
    for h, a in res:
        auc[h] = a
    top = np.argsort(-auc)[:k]
    return auc, [divmod(int(i), H) for i in top]


auc_a, top_a20 = rank(y_adh, 20)
auc_a32, top_a32 = rank(y_adh, 32)
auc_r, top_r20 = rank(y_rel, 20)
auc_r32, top_r32 = rank(y_rel, 32)

rows_out = []
for k, ta, tr_ in ((20, top_a20, top_r20), (32, top_a32, top_r32)):
    inter = len(set(map(tuple, ta)) & set(map(tuple, tr_)))
    exp = k * k / (L * H)
    rho = float(np.corrcoef(auc_a, auc_r)[0, 1])
    rows_out.append([k, inter, f"{exp:.4f}", f"{rho:.4f}", f"{float(np.mean([0 for _ in ta])):.4f}"])
    print(f"K={k} inter={inter} exp={exp:.3f} spearman={rho:.3f}")

with (OUT / "t_label_ctrl.tsv").open("w", encoding="utf-8") as f:
    f.write("k\tintersection_n\trandom_expectation\tspearman_rho\tseed\n")
    for r in rows_out:
        f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t2025\n")
    f.write("# T11: 同一批 ch4 Qwen 训练数据与提示；标签A=依从性(y)，标签B=相关性替代(gold_slot==0)；"
            "80/20 按查询划分，L1/C=1.0/balanced；inter=两个标签各自 top-K 的交集；"
            "exp=kK/(L*H)；rho=逐头 AUC 的 Spearman\n")
print("saved")
