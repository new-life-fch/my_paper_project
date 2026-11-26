#!/usr/bin/env python
"""71_direction_table.py — 方向对比赛总表（val，α=4）

对每个模型 × 三种方向（com / w / noise），报告：
  1) 相对基线的 ΔF1 与 95% CI；
  2) 相对"同方向的随机对照"的 ΔF1 与 CI。

用法：python scripts/71_direction_table.py [--split val] [--alpha 4.0]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

TAGS = ["llama32_3b_inst", "llama31_8b_inst", "qwen25_7b_inst", "mistral_7b_inst"]
DIRS = {"com": "", "w": "wdir_", "noise": "noisedir_"}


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


def boot(base: np.ndarray, treat: np.ndarray, n: int = 5000, seed: int = 2025):
    rng = np.random.default_rng(seed)
    m = len(base)
    d = np.empty(n)
    for b in range(n):
        idx = rng.integers(0, m, m)
        d[b] = treat[idx].mean() - base[idx].mean()
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), float((d <= 0).mean())


def pair(a: dict, b: dict):
    qs = sorted(set(a) & set(b))
    if len(qs) < 50:
        return None
    x = np.array([a[q]["f1"] for q in qs])
    y = np.array([b[q]["f1"] for q in qs])
    return boot(x, y), len(qs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", default="results/score")
    ap.add_argument("--split", default="val")
    ap.add_argument("--alpha", default="4.0")
    args = ap.parse_args()
    S = Path(args.scores)
    s, a = args.split, args.alpha

    print(f"{'model':20s} {'dir':6s} {'F1':>6s} {'d_vs_base':>10s} {'CI':>16s} {'d_vs_rand':>10s} {'CI':>16s}")
    for tag in TAGS:
        base = load(S / f"{tag}_{s}_rag_strict_a0.0.jsonl")
        if not base:
            continue
        for name, prefix in DIRS.items():
            cond = load(S / f"{tag}_{prefix}{s}_edit_strict_a{a}.jsonl")
            rand_key = "randdir_" if name == "com" else f"{prefix.rstrip('_')}_rand_"
            rand = load(S / f"{tag}_{rand_key}{s}_edit_strict_a{a}.jsonl")
            if not cond:
                print(f"{tag:20s} {name:6s} {'—':>6s}")
                continue
            f1 = 100 * np.mean([v["f1"] for v in cond.values()])
            rb = pair(base, cond)
            rr = pair(rand, cond) if rand else None
            if rb:
                (d1, lo1, hi1, p1), n1 = rb
                s1 = f"{100*d1:+9.2f} [{100*lo1:+6.2f},{100*hi1:+6.2f}]"
            else:
                s1 = " " * 10 + " " * 16
            if rr:
                (d2, lo2, hi2, p2), n2 = rr
                s2 = f"{100*d2:+9.2f} [{100*lo2:+6.2f},{100*hi2:+6.2f}]"
            else:
                s2 = " " * 10 + " " * 16
            print(f"{tag:20s} {name:6s} {f1:6.2f} {s1} {s2}")


if __name__ == "__main__":
    main()
