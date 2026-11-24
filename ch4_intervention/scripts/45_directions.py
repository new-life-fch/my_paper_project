#!/usr/bin/env python
"""45_directions.py — 生成三种干预方向的头文件（供 30_generate.py --heads 使用）

三种方向（同一批选中的头）：
  1. com    质心差 mean(pos) − mean(neg)（默认，已在 40_probe 导出）
  2. w      逐头探针权重（标准化空间系数映射回原始空间）
  3. noise  干净上下文质心 − 噪声上下文质心（旧 EvidITI 的构念）

尺度 σ 一律 = 训练集（噪声上下文）沿方向的投影标准差。

用法：
  python scripts/45_directions.py --tag llama32_3b_inst --k 32
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression


def load_labels(path: Path) -> dict[int, dict]:
    out = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            r = json.loads(line)
            out[int(r["query_id"])] = r
    return out


def rows_for(z, labels: dict[int, dict]):
    id2row = {int(q): i for i, q in enumerate(z["query_ids"])}
    idx = [id2row[q] for q in labels if q in id2row]
    ys = [labels[q]["y"] for q in labels if q in id2row]
    return np.array(idx), np.array(ys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="llama32_3b_inst")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--data", default="data")
    ap.add_argument("--probes", default="results/probes")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--also-random", action="store_true", help="同时导出同范数随机方向作为对照")
    args = ap.parse_args()

    data = Path(args.data)
    heads_blob = json.loads((Path(args.probes) / f"{args.tag}_k{args.k}_heads.json").read_text())
    heads = [tuple(h) for h in heads_blob["heads"]]

    lab = load_labels(data / "labels_train.jsonl")
    z = np.load(data / "acts" / args.tag / "train.npz")
    zc = np.load(data / "acts" / f"{args.tag}_clean" / "train.npz")
    assert np.array_equal(z["query_ids"], zc["query_ids"]), "rag/clean 行不对齐"
    idx, y = rows_for(z, lab)
    print(f"[data] rows={len(idx)} pos={y.mean():.3f} heads={len(heads)}")

    dirs_com, dirs_w, dirs_noise, sig_com, sig_w, sig_noise = {}, {}, {}, {}, {}, {}
    for l, h in heads:
        x = z["head"][idx, l, h, :].astype(np.float32)
        xc = zc["head"][idx, l, h, :].astype(np.float32)
        mu, sd = x.mean(0), x.std(0) + 1e-6
        key = f"{l},{h}"

        v_com = x[y == 1].mean(0) - x[y == 0].mean(0)
        v_com /= np.linalg.norm(v_com) + 1e-8
        dirs_com[key] = v_com.round(5).tolist()
        sig_com[key] = float(np.std(x @ v_com))

        clf = LogisticRegression(C=args.C, solver="liblinear", max_iter=1000).fit((x - mu) / sd, y)
        w = clf.coef_[0] / sd  # 映射回原始空间
        w /= np.linalg.norm(w) + 1e-8
        dirs_w[key] = w.astype(np.float32).round(5).tolist()
        sig_w[key] = float(np.std(x @ w))

        v_n = xc.mean(0) - x.mean(0)
        v_n /= np.linalg.norm(v_n) + 1e-8
        dirs_noise[key] = v_n.astype(np.float32).round(5).tolist()
        sig_noise[key] = float(np.std(x @ v_n))

        print(f"  ({l},{h}) |com|·|noise| cos={float(v_com @ v_n):+.3f} | |w|·|com| cos={float(w @ v_com):+.3f}")

    for name, dirs, sig in [
        ("com", dirs_com, sig_com),
        ("wdir", dirs_w, sig_w),
        ("noisedir", dirs_noise, sig_noise),
    ]:
        blob = {"tag": args.tag, "K": len(heads), "heads": [list(h) for h in heads], "dirs": dirs, "sigmas": sig}
        path = Path(args.probes) / f"{args.tag}_k{args.k}_{name}.json"
        path.write_text(json.dumps(blob))
        print(f"[save] {path}")

        if args.also_random:
            rng = np.random.default_rng(2025)
            rdirs = {}
            for key in dirs:
                v = rng.normal(size=128).astype(np.float32)
                rdirs[key] = (v / np.linalg.norm(v)).round(5).tolist()
            rblob = {"tag": args.tag, "K": len(heads), "heads": [list(h) for h in heads], "dirs": rdirs, "sigmas": sig}
            rpath = Path(args.probes) / f"{args.tag}_k{args.k}_{name}_rand.json"
            rpath.write_text(json.dumps(rblob))
            print(f"[save] {rpath}")


if __name__ == "__main__":
    main()
