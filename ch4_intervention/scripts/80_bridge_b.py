#!/usr/bin/env python
"""80_bridge_b.py — 衔接 B：第三章（相关性）选头 vs 第四章（依从性）选头

对每个模型：
  1. 用第三章的激活缓存重训逐头探针（同第三章口径：C=1.0、liblinear、验证集 AUC 排序），
     取 top-20 作为"相关性头"；
  2. 读第四章的逐头 AUC 矩阵与 top-K 列表（results/probes/<tag>.json）；
  3. 报告：重合数（对随机期望）、Jaccard、逐头 AUC 的 Spearman、层分布（相对深度）。

产物：ch4_intervention/results/bridge_b.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

PAIRS = {
    "llama32_3b_inst": "llama32_3b_instruct_q1500_instruct",
    "llama31_8b_inst": "llama31_8b_instruct_q1500_instruct",
    "mistral_7b_inst": "mistral_7b_instruct_q1500_instruct",
    "qwen25_7b_inst": "qwen25_7b_instruct_q1500_instruct",
    "llama32_3b": "llama32_3b_q1500_instruct",
    "llama31_8b": "llama31_8b_q1500_instruct",
    "mistral_7b": "mistral_7b_q1500_instruct",
    "qwen25_7b": "qwen25_7b_q1500_instruct",
}


def head_matrix(z, n_layers: int, n_heads: int):
    acts = z["acts"].float().numpy()  # (N, L*H, D)
    return acts.reshape(acts.shape[0], n_layers, n_heads, acts.shape[-1])


def rank_ch3(cache_dir: Path, C: float = 1.0):
    meta = json.loads((cache_dir / "meta.json").read_text())
    L, H = meta["n_layers"], meta["n_heads"]
    import torch

    dtr = torch.load(cache_dir / "attn_train.pt", map_location="cpu", weights_only=False)
    dva = torch.load(cache_dir / "attn_val.pt", map_location="cpu", weights_only=False)
    Xtr, ytr = head_matrix(dtr, L, H), dtr["labels"].numpy()
    Xva, yva = head_matrix(dva, L, H), dva["labels"].numpy()
    auc = np.zeros((L, H), dtype=np.float32)
    for l in range(L):
        for h in range(H):
            xtr, xva = Xtr[:, l, h, :], Xva[:, l, h, :]
            # 与 scripts/significance.py（论文第三章）完全同协议：
            # L1、C=1.0、liblinear、class_weight=balanced、raw 特征不标准化
            clf = LogisticRegression(penalty="l1", C=C, solver="liblinear",
                                     max_iter=3000, class_weight="balanced", random_state=42)
            clf.fit(xtr, ytr)
            auc[l, h] = roc_auc_score(yva, clf.decision_function(xva))
    order = np.argsort(-auc.reshape(-1))
    top20 = [(int(i // H), int(i % H)) for i in order[:20]]
    return auc, top20, L, H


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ch3-cache", default="/root/autodl-tmp/my_paper_project/results/cache")
    ap.add_argument("--probes", default="results/probes")
    ap.add_argument("--out", default="results/bridge_b.json")
    ap.add_argument("--k-ch4", type=int, default=32)
    args = ap.parse_args()

    out = {}
    for tag, cache_name in PAIRS.items():
        probe_path = Path(args.probes) / f"{tag}.json"
        cache_dir = Path(args.ch3_cache) / cache_name
        if not probe_path.exists() or not cache_dir.exists():
            continue
        ch4 = json.loads(probe_path.read_text())
        auc_ch4 = np.array(ch4["auc_matrix"])
        top4 = [tuple(x) for x in ch4["topk"][str(args.k_ch4)]]

        auc3, top3, L, H = rank_ch3(cache_dir)
        set3, set4 = set(top3), set(top4)
        inter = len(set3 & set4)
        expected = args.k_ch4 * 20 / (L * H)
        rho = spearmanr(auc3.reshape(-1), auc_ch4.reshape(-1)).statistic
        out[tag] = {
            "L": L,
            "H": H,
            "ch3_top20": top3,
            "ch4_topk": top4,
            "inter": inter,
            "expected_by_chance": round(expected, 2),
            "jaccard": round(inter / len(set3 | set4), 3),
            "spearman": round(float(rho), 3),
            "ch3_mean_relative_depth": round(float(np.mean([l / (L - 1) for l, _ in top3])), 3),
            "ch4_mean_relative_depth": round(float(np.mean([l / (L - 1) for l, _ in top4])), 3),
        }
        print(f"{tag}: L={L} H={H} overlap={inter} (chance {expected:.2f}) rho={rho:+.3f} "
              f"depth3={out[tag]['ch3_mean_relative_depth']:.2f} depth4={out[tag]['ch4_mean_relative_depth']:.2f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"[save] {args.out}")


if __name__ == "__main__":
    main()
