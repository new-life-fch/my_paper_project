#!/usr/bin/env python
"""72_pooled.py — 跨模型分层合并检验（预注册的主检验）

对每个模型：逐 query 配对 F1 差；在每个模型内部做 query 级 bootstrap，
得到"分层合并均值"的零分布与置信区间（同时报逐模型效应）。

用法：python scripts/72_pooled.py --split val --alpha 4.0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TAGS = ["llama32_3b_inst", "llama31_8b_inst", "qwen25_7b_inst", "mistral_7b_inst"]


def load(path: Path) -> dict[int, dict]:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[int(r["query_id"])] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="results/score")
    ap.add_argument("--split", default="val")
    ap.add_argument("--alpha", default="4.0")
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()
    S = Path(args.scores)

    per_model = {}
    for tag in TAGS:
        base_path = S / f"{tag}_{args.split}_rag_strict_a0.0.jsonl"
        if not base_path.exists():
            base_path = S / f"{tag}_{args.split}_rag_strict_a{args.alpha}.jsonl"
        b = load(base_path)
        t = load(S / f"{tag}_{args.split}_edit_strict_a{args.alpha}.jsonl")
        qs = sorted(set(b) & set(t))
        if len(qs) < 200:
            continue
        bf = np.array([b[q]["f1"] for q in qs])
        tf = np.array([t[q]["f1"] for q in qs])
        per_model[tag] = (bf, tf)
        print(f"{tag:22s} n={len(qs):5d} ΔF1={100*(tf.mean()-bf.mean()):+.2f}pp")

    rng = np.random.default_rng(2025)
    boots = []
    for _ in range(args.n_boot):
        vals = []
        for tag, (bf, tf) in per_model.items():
            n = len(bf)
            idx = rng.integers(0, n, n)
            vals.append(tf[idx].mean() - bf[idx].mean())
        boots.append(np.mean(vals))
    boots = np.array(boots)
    d = float(np.mean([tf.mean() - bf.mean() for bf, tf in per_model.values()]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = float((boots <= 0).mean())
    print(f"\npooled (stratified by model): ΔF1 = {100*d:+.2f}pp  CI=[{100*lo:+.2f},{100*hi:+.2f}]  p_le0={p:.4f}  k={len(per_model)}")


if __name__ == "__main__":
    main()
