#!/usr/bin/env python
"""60_analyze.py — 配对自助法（query 级重采样）与判据

用法：
  python scripts/60_analyze.py --base results/score/A.jsonl --treat results/score/B.jsonl \
      --out results/analysis/AB.json --n-boot 5000

指标：F1（主）、correct（辅）、EM（辅）；差值全部按同一 query 配对。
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


def paired_bootstrap(base: np.ndarray, treat: np.ndarray, n_boot: int, seed: int = 2025):
    rng = np.random.default_rng(seed)
    n = len(base)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[b] = treat[idx].mean() - base[idx].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_le0 = float((diffs <= 0).mean())
    return {
        "mean_base": float(base.mean()),
        "mean_treat": float(treat.mean()),
        "delta": float(treat.mean() - base.mean()),
        "ci95": [float(lo), float(hi)],
        "p_le0": p_le0,
        "n": int(n),
        "n_boot": n_boot,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--treat", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    b = load(Path(args.base))
    t = load(Path(args.treat))
    qids = sorted(set(b) & set(t))
    if not qids:
        raise SystemExit("no overlapping query ids")
    res = {"n_overlap": len(qids), "base": args.base, "treat": args.treat}
    for key in ("f1", "correct", "em"):
        bv = np.array([b[q][key] for q in qids], dtype=float)
        tv = np.array([t[q][key] for q in qids], dtype=float)
        res[key] = paired_bootstrap(bv, tv, args.n_boot)
        r = res[key]
        print(
            f"{key:8s} base={100*r['mean_base']:.2f} treat={100*r['mean_treat']:.2f} "
            f"Δ={100*r['delta']:+.2f}pp CI=[{100*r['ci95'][0]:+.2f},{100*r['ci95'][1]:+.2f}] "
            f"p_le0={r['p_le0']:.4f} n={r['n']}"
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
