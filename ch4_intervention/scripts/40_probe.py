#!/usr/bin/env python
"""40_probe.py — 逐头探针、验证集选头、方向与尺度

口径（与第三章一致）：
  * 每个 (l,h) 一个逻辑回归，C=1.0，liblinear，按训练集统计量标准化；
  * 排序依据 = 验证集 AUC；
  * 只用 L0 通过的样本（模型在干净上下文下答得对）；
  * 方向 = 正负样本激活质心差（单位化），尺度 = 训练集上沿方向的投影标准差。

产物：results/probes/<tag>.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

KS = [16, 32, 48, 64, 96]


def load_labels(path: Path) -> dict[int, dict]:
    out = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            r = json.loads(line)
            out[int(r["query_id"])] = r
    return out


def load_acts(path: Path) -> dict:
    z = np.load(path)
    return {int(q): i for i, q in enumerate(z["query_ids"])}, z


def build_matrix(tag_dir: Path, split: str, labels: dict[int, dict], min_f1: float):
    id2row, z = load_acts(tag_dir / f"{split}.npz")
    head = z["head"]  # (N,L,H,hd)
    rows, ys = [], []
    for qid, lab in labels.items():
        if qid not in id2row:
            continue
        if lab["l0"] != 1:  # L2：只用干净上下文答得对的
            continue
        rows.append(id2row[qid])
        ys.append(lab["y"])
    X = head[rows].astype(np.float32)  # (n,L,H,hd)
    return X, np.array(ys, dtype=np.int64)


def text_features(rows: list[dict], labels: dict[int, dict]) -> np.ndarray:
    """纯文本基线：不看激活，只用上下文统计量。"""
    feats = []
    for r in rows:
        qid = int(r["query_id"])
        lab = labels.get(qid)
        if lab is None:
            continue
        feats.append(
            [
                r["gold_slot"],
                len(r["query"].split()),
                len(r["answers"][0].split()),
                r["n_unselected"],
                r["cov_noise_max"],
            ]
        )
    return np.array(feats, dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="llama32_3b_inst")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results/probes")
    ap.add_argument("--C", type=float, default=1.0)
    args = ap.parse_args()

    data = Path(args.data)
    tag_dir = data / "acts" / args.tag
    lab_train = load_labels(data / "labels_train.jsonl")
    lab_val = load_labels(data / "labels_val.jsonl")
    Xtr, ytr = build_matrix(tag_dir, "train", lab_train, 0.0)
    Xva, yva = build_matrix(tag_dir, "val", lab_val, 0.0)
    print(f"[data] train={Xtr.shape} pos={ytr.mean():.3f} | val={Xva.shape} pos={yva.mean():.3f}", flush=True)
    assert Xtr.shape[0] > 100 and 0.2 < ytr.mean() < 0.8, "类别极不平衡或样本太少"

    L, H, hd = Xtr.shape[1:]
    auc = np.zeros((L, H), dtype=np.float32)
    dirs: dict[str, list[float]] = {}
    sigmas: dict[str, float] = {}

    for l in range(L):
        for h in range(H):
            xtr = Xtr[:, l, h, :]
            xva = Xva[:, l, h, :]
            mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
            clf = LogisticRegression(C=args.C, solver="liblinear", max_iter=1000)
            clf.fit((xtr - mu) / sd, ytr)
            auc[l, h] = roc_auc_score(yva, clf.decision_function((xva - mu) / sd))
            # 方向与尺度（原始空间）
            pos, neg = xtr[ytr == 1], xtr[ytr == 0]
            v = pos.mean(0) - neg.mean(0)
            v = v / (np.linalg.norm(v) + 1e-8)
            dirs[f"{l},{h}"] = v.astype(np.float32).round(5).tolist()
            sigmas[f"{l},{h}"] = float(np.std(xtr @ v))
        print(f"  layer {l+1}/{L} best={auc[l].max():.3f}", flush=True)

    flat = auc.reshape(-1)
    order = np.argsort(-flat)
    ranking = [[int(i // H), int(i % H), float(flat[i])] for i in order]
    topk = {}
    for k in KS:
        topk[str(k)] = [[int(i // H), int(i % H)] for i in order[:k]]

    # 组合探针（与第三章 attn 探针同规格）：top-K 拼接后标准化再训一个 LR
    combined = {}
    for k in KS:
        sel = topk[str(k)]
        ftr = np.concatenate([Xtr[:, l, h, :] for l, h in sel], axis=1)
        fva = np.concatenate([Xva[:, l, h, :] for l, h in sel], axis=1)
        mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
        clf = LogisticRegression(C=args.C, solver="liblinear", max_iter=1000)
        clf.fit((ftr - mu) / sd, ytr)
        combined[str(k)] = float(roc_auc_score(yva, clf.decision_function((fva - mu) / sd)))
        print(f"  combined K={k}: val AUC={combined[str(k)]:.3f}", flush=True)

    # 纯文本基线
    rows_tr = [json.loads(x) for x in (data / "contexts_train.jsonl").read_text(encoding="utf-8").split("\n") if x.strip()]
    rows_va = [json.loads(x) for x in (data / "contexts_val.jsonl").read_text(encoding="utf-8").split("\n") if x.strip()]
    ftr = text_features([r for r in rows_tr if lab_train.get(int(r["query_id"]), {}).get("l0") == 1], lab_train)
    ytr_t = np.array([lab_train[int(r["query_id"])]["y"] for r in rows_tr if lab_train.get(int(r["query_id"]), {}).get("l0") == 1])
    fva = text_features([r for r in rows_va if lab_val.get(int(r["query_id"]), {}).get("l0") == 1], lab_val)
    yva_t = np.array([lab_val[int(r["query_id"])]["y"] for r in rows_va if lab_val.get(int(r["query_id"]), {}).get("l0") == 1])
    mu, sd = ftr.mean(0), ftr.std(0) + 1e-6
    base = LogisticRegression(C=1.0, max_iter=1000).fit((ftr - mu) / sd, ytr_t)
    base_auc = float(roc_auc_score(yva_t, base.decision_function((fva - mu) / sd)))

    out = {
        "tag": args.tag,
        "n_train": int(Xtr.shape[0]),
        "n_val": int(Xva.shape[0]),
        "pos_rate_train": float(ytr.mean()),
        "pos_rate_val": float(yva.mean()),
        "auc_matrix": auc.round(4).tolist(),
        "ranking": ranking[:200],
        "topk": topk,
        "dirs": {k: dirs[k] for k in [f"{l},{h}" for l, h in topk["96"]]},
        "sigmas": {k: sigmas[k] for k in [f"{l},{h}" for l, h in topk["96"]]},
        "combined_auc": combined,
        "text_baseline_auc": base_auc,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.tag}.json"
    path.write_text(json.dumps(out, ensure_ascii=False))

    # 导出 30_generate.py --heads 直接可用的文件
    for k in KS:
        heads = topk[str(k)]
        blob = {
            "tag": args.tag,
            "K": k,
            "heads": heads,
            "dirs": {f"{l},{h}": dirs[f"{l},{h}"] for l, h in heads},
            "sigmas": {f"{l},{h}": sigmas[f"{l},{h}"] for l, h in heads},
            "val_auc_mean_heads": float(np.mean([auc[l, h] for l, h in heads])),
            "val_auc_combined": combined[str(k)],
        }
        (out_dir / f"{args.tag}_k{k}_heads.json").write_text(json.dumps(blob))
    print(f"[save] {path} top AUC={ranking[0][2]:.3f} at {ranking[0][:2]} | text-baseline AUC={base_auc:.3f}")


if __name__ == "__main__":
    main()
