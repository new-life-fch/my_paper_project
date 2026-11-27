#!/usr/bin/env python
"""build_tables_data.py — 从新缓存重算四读出器的 val/test AUC 与逐头 AUC 矩阵

与 scripts/significance.py 完全同一协议：
  * 逐头排序：L1、C=1.0、liblinear、balanced、max_iter=3000、raw 特征（不标准化）
  * 末层/残差层：StandardScaler + L2 LR（同 lr() 的超参）
  * top-k=20 拼接后再用 L2 LR（不标准化）
  * 选层/选头只用 val，test 只报告

产物：_work/<tag>_readers.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_JOBS = 14


def lr(penalty="l2"):
    return LogisticRegression(penalty=penalty, C=1.0,
                              solver="lbfgs" if penalty == "l2" else "liblinear",
                              max_iter=3000, class_weight="balanced", random_state=42)


def auc(y, s):
    try:
        return float(roc_auc_score(y, s))
    except ValueError:
        return 0.5


def load(cache, scheme, split):
    d = torch.load(os.path.join(cache, f"{scheme}_{split}.pt"), map_location="cpu", weights_only=False)
    return d["acts"].to(torch.float32).numpy(), d["labels"].numpy(), d.get("query_ids")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", default="/root/autodl-tmp/my_paper_project/ch3/results/cache")
    ap.add_argument("--out", default="_work")
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--tags", default="llama32_3b,llama31_8b,mistral_7b,qwen25_7b,"
                                    "llama32_3b_instruct,llama31_8b_instruct,"
                                    "mistral_7b_instruct,qwen25_7b_instruct")
    args = ap.parse_args()
    Path(args.out).mkdir(exist_ok=True, parents=True)

    for tag in args.tags.split(","):
        cache = os.path.join(args.cache_root, f"{tag}_q1500_instruct")
        jcache = os.path.join(args.cache_root, f"{tag}_q1500_judge")
        if not os.path.isdir(cache):
            print(f"skip {tag}: no cache"); continue
        Atr, ytr, _ = load(cache, "attn", "train")
        Ava, yva, _ = load(cache, "attn", "val")
        Ate, yte, qte = load(cache, "attn", "test")
        Rtr, _, _ = load(cache, "resid", "train")
        Rva, _, _ = load(cache, "resid", "val")
        Rte, _, _ = load(cache, "resid", "test")
        jtr = torch.load(os.path.join(jcache, "judge_train.pt"), map_location="cpu", weights_only=False)
        jva = torch.load(os.path.join(jcache, "judge_val.pt"), map_location="cpu", weights_only=False)
        jte = torch.load(os.path.join(jcache, "judge_test.pt"), map_location="cpu", weights_only=False)

        assert len(ytr) == len(Atr) and len(yva) == len(Ava) and len(yte) == len(Ate)
        assert np.array_equal(jva["labels"].numpy(), yva)

        # zero-shot judge
        j_val = auc(yva, jva["scores"].numpy())
        j_test = auc(yte, jte["scores"].numpy())

        # final-layer residual probe
        m_fin = make_pipeline(StandardScaler(), lr()).fit(Rtr[:, -1, :], ytr)
        fin_val = auc(yva, m_fin.predict_proba(Rva[:, -1, :])[:, 1])
        fin_test = auc(yte, m_fin.predict_proba(Rte[:, -1, :])[:, 1])

        n_layers = Rtr.shape[1]

        def layer_auc(li):
            m = make_pipeline(StandardScaler(), lr()).fit(Rtr[:, li, :], ytr)
            return auc(yva, m.predict_proba(Rva[:, li, :])[:, 1])

        va = np.array(Parallel(n_jobs=N_JOBS)(delayed(layer_auc)(li) for li in range(n_layers)))

        def layer_auc_test(li):
            m = make_pipeline(StandardScaler(), lr()).fit(Rtr[:, li, :], ytr)
            return auc(yte, m.predict_proba(Rte[:, li, :])[:, 1])

        ta = np.array(Parallel(n_jobs=N_JOBS)(delayed(layer_auc_test)(li) for li in range(n_layers)))
        best_layer = int(np.argmax(va))
        m_best = make_pipeline(StandardScaler(), lr()).fit(Rtr[:, best_layer, :], ytr)
        best_val = float(va[best_layer])
        best_test = auc(yte, m_best.predict_proba(Rte[:, best_layer, :])[:, 1])

        # per-head (now genuinely per-head) AUC on val
        n_heads = Atr.shape[1]

        def head_auc(h):
            p = lr(penalty="l1").fit(Atr[:, h, :], ytr)
            return auc(yva, p.predict_proba(Ava[:, h, :])[:, 1])

        hvauc = np.array(Parallel(n_jobs=N_JOBS)(delayed(head_auc)(h) for h in range(n_heads)))
        sel = np.argsort(hvauc)[::-1][: args.topk]

        def feats(X):
            return np.concatenate([X[:, h, :] for h in sel], axis=1)

        m_attn = lr().fit(feats(Atr), ytr)
        attn_val = auc(yva, m_attn.predict_proba(feats(Ava))[:, 1])
        attn_test = auc(yte, m_attn.predict_proba(feats(Ate))[:, 1])

        meta = json.loads(Path(cache, "meta.json").read_text())
        rec = {
            "tag": tag, "n_train": int(len(ytr)), "n_val": int(len(yva)), "n_test": int(len(yte)),
            "n_heads_total": int(n_heads),
            "n_layers": int(meta["n_layers"]), "n_heads_per_layer": int(meta["n_heads"]),
            "readers": {
                "zeroshot": {"val": round(j_val, 4), "test": round(j_test, 4)},
                "final": {"val": round(fin_val, 4), "test": round(fin_test, 4)},
                "bestres": {"val": round(best_val, 4), "test": round(best_test, 4),
                            "layer": best_layer},
                "attn": {"val": round(attn_val, 4), "test": round(attn_test, 4),
                         "k": args.topk},
            },
            "resid_layer_val_auc": [round(float(x), 4) for x in va],
            "resid_layer_test_auc": [round(float(x), 4) for x in ta],
            "head_val_auc": [round(float(x), 5) for x in hvauc],
            "selected_top20": [int(x) for x in sel],
        }
        out = Path(args.out) / f"{tag}_readers.json"
        out.write_text(json.dumps(rec))
        print(f"{tag}: judge {j_test:.3f} final {fin_test:.3f} bestres {best_test:.3f}(L{best_layer}) "
              f"attn {attn_test:.3f} | val: {j_val:.3f}/{fin_val:.3f}/{best_val:.3f}/{attn_val:.3f}")


if __name__ == "__main__":
    main()
