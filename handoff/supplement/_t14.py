"""T14：导出测试集逐头 AUC（8 模型 × L×H）。"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path("/root/autodl-tmp/my_paper_project")
CACHE = ROOT / "ch3/results/cache"
OUT = ROOT / "handoff/supplement/ch3"
N_JOBS = 12
TAGS = ["llama32_3b", "llama31_8b", "mistral_7b", "qwen25_7b",
        "llama32_3b_instruct", "llama31_8b_instruct",
        "mistral_7b_instruct", "qwen25_7b_instruct"]
KEY = {"llama32_3b": "llama32_3b", "llama32_3b_instruct": "llama32_3b_inst",
       "llama31_8b": "llama31_8b", "llama31_8b_instruct": "llama31_8b_inst",
       "mistral_7b": "mistral7b", "mistral_7b_instruct": "mistral7b_inst",
       "qwen25_7b": "qwen25_7b", "qwen25_7b_instruct": "qwen25_7b_inst"}


def load(tag, split):
    d = torch.load(CACHE / f"{tag}_q1500_instruct/attn_{split}.pt", map_location="cpu", weights_only=False)
    return d["acts"].to(torch.float32).numpy(), d["labels"].numpy()


def lr():
    return LogisticRegression(penalty="l1", C=1.0, solver="liblinear", max_iter=3000,
                              class_weight="balanced", random_state=42)


rows = []
for tag in TAGS:
    Atr, ytr = load(tag, "train")
    Ate, yte = load(tag, "test")
    L = json.loads((ROOT / f"handoff/ch3_headfix/_work/{tag}_readers.json").read_text())
    nl, nh = L["n_layers"], L["n_heads_per_layer"]
    va = np.array(L["head_val_auc"])

    def f(h):
        p = lr().fit(Atr[:, h, :], ytr)
        return h, roc_auc_score(yte, p.predict_proba(Ate[:, h, :])[:, 1])

    res = Parallel(n_jobs=N_JOBS)(delayed(f)(h) for h in range(Atr.shape[1]))
    ta = np.zeros(Atr.shape[1])
    for h, a in res:
        ta[h] = a
    order = np.argsort(-va)
    rank = np.empty_like(order); rank[order] = np.arange(1, len(order) + 1)
    for idx in range(nl * nh):
        l, h = divmod(idx, nh)
        rows.append([KEY[tag], l, h, nl, nh, f"{va[idx]:.4f}", f"{ta[idx]:.4f}", int(rank[idx])])
    rho = np.corrcoef(va, ta)[0, 1]
    print(f"{tag}: val-test per-head r={rho:.4f}", flush=True)

with (OUT / "t_perhead_test.tsv").open("w", encoding="utf-8") as f:
    f.write("model_key\tlayer\thead\tnh_layers\tnh_heads\tval_auc\ttest_auc\trank_in_model\n")
    for r in rows:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# T14: 每模型 L×H；探针 L1/C=1.0/balanced 在 train 拟合；rank 按 val_auc 降序（0-based head）\n")
print("rows", len(rows))
