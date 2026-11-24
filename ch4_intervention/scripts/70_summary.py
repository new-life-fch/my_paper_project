#!/usr/bin/env python
"""70_summary.py — 把一个模型在 val 上的所有条件汇总成一张表（含配对 CI）

用法：python scripts/70_summary.py --tag llama32_3b_inst [--split val]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(path: Path) -> dict[int, dict]:
    out = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            r = json.loads(line)
            out[int(r["query_id"])] = r
    return out


def boot(base: np.ndarray, treat: np.ndarray, n_boot: int = 5000, seed: int = 2025):
    rng = np.random.default_rng(seed)
    n = len(base)
    d = np.array([treat[(i := rng.integers(0, n, n))].mean() - base[i].mean() for _ in range(n_boot)])
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), float((d <= 0).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="llama32_3b_inst")
    ap.add_argument("--split", default="val")
    ap.add_argument("--scores", default="results/score")
    args = ap.parse_args()

    base_path = Path(args.scores) / f"{args.tag}_{args.split}_rag_strict_a0.0.jsonl"
    base = load(base_path)
    rows = []
    cands = [p for p in Path(args.scores).glob(f"*_{args.split}_*_strict_a*.jsonl")
             if p.name.startswith(args.tag + "_")]
    for path in sorted(cands):
        d = load(path)
        qs = sorted(set(base) & set(d))
        if not qs:
            continue
        bf = np.array([base[q]["f1"] for q in qs])
        tf = np.array([d[q]["f1"] for q in qs])
        bc = np.array([base[q]["correct"] for q in qs], float)
        tc = np.array([d[q]["correct"] for q in qs], float)
        be = np.array([base[q]["em"] for q in qs], float)
        te = np.array([d[q]["em"] for q in qs], float)
        df1, lo, hi, pv = boot(bf, tf)
        dc = tc.mean() - bc.mean()
        de = te.mean() - be.mean()
        name = path.name.replace(".jsonl", "").replace(f"_{args.split}_", " ").replace("_strict", "").replace(args.tag + "_", "")
        rows.append((name, 100 * tf.mean(), 100 * df1, 100 * lo, 100 * hi, pv, 100 * dc, 100 * de))

    print(f"{'condition':28s} {'F1':>6s} {'dF1':>7s} {'CI':>17s} {'p_le0':>6s} {'dCorr':>7s} {'dEM':>7s}")
    for name, f1, df1, lo, hi, pv, dc, de in rows:
        print(f"{name:28s} {f1:6.2f} {df1:+7.2f} [{lo:+6.2f},{hi:+6.2f}] {pv:6.3f} {dc:+7.2f} {de:+7.2f}")


if __name__ == "__main__":
    main()
