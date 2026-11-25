#!/usr/bin/env python
"""export_figure_data.py — 把四张图用到的数据导出成小的 CSV，供独立复现

在仓库 `ch4_intervention/` 下运行：
    python scripts/export_figure_data.py --out /root/autodl-tmp/ch4-修改版-1

输出（写到 <out>/data/）：
  fig_suppression.csv   8 个模型的抑制率与 ΔF1（图 4.1）
  fig_noise.csv         5 个段数档的 ΔF1 与 95% CI（图 4.2）
  fig_direction.csv     4 模型 × 3 方向的 ΔF1 与 CI（图 4.3）
  fig_targets.csv       2 个范数 × 5 种头集合的 ΔF1 与 CI（图 4.4）
  per_query_f1.csv      画图用到的全部逐查询 F1 / correct / 是否抑制（可重算 CI）

口径与论文一致：ΔF1 = 干预 − 基线（百分点）；CI 为查询级配对自助法
（3000 次，seed=2025）；抑制 = 输出为空串或以 unknown 开头。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

S = Path("results/score")

MODELS = [
    ("Llama-3.2-3B-Instruct", "llama32_3b_inst"),
    ("Llama-3.1-8B-Instruct", "llama31_8b_inst"),
    ("Qwen2.5-7B-Instruct", "qwen25_7b_inst"),
    ("Mistral-7B-Instruct-v0.3", "mistral_7b_inst"),
    ("Llama-3.2-3B-base", "llama32_3b"),
    ("Llama-3.1-8B-base", "llama31_8b"),
    ("Mistral-7B-base", "mistral_7b"),
    ("Qwen2.5-7B-base", "qwen25_7b"),
]
DIRECTIONS = [("com", ""), ("w", "wdir_"), ("noise", "noisedir_")]
HEADSETS = ["ch3", "ch4", "rand", "ch4rdir", "randrdir"]
NORMS = ["71.5", "136.0"]


def load(name: str) -> dict[int, dict]:
    p = S / name
    out = {}
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[int(r["query_id"])] = r
    return out


def boot_ci(base: dict, treat: dict, n: int = 3000, seed: int = 2025):
    qs = sorted(set(base) & set(treat))
    b = np.array([base[q]["f1"] for q in qs])
    t = np.array([treat[q]["f1"] for q in qs])
    rng = np.random.default_rng(seed)
    m = len(qs)
    d = np.array([t[(i := rng.integers(0, m, m))].mean() - b[i].mean() for _ in range(n)])
    return (
        100 * (t.mean() - b.mean()),
        100 * np.percentile(d, 2.5),
        100 * np.percentile(d, 97.5),
        float((d <= 0).mean()),
        len(qs),
        100 * b.mean(),
        100 * t.mean(),
    )


def is_suppressed(pred: str) -> int:
    p = (pred or "").strip().lower()
    return int((not p) or p.startswith("unknown"))


def find(pattern: str) -> str | None:
    hits = sorted(S.glob(pattern))
    return hits[-1].name if hits else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/autodl-tmp/ch4-修改版-1")
    args = ap.parse_args()
    data_dir = Path(args.out) / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    per_query = []  # figure, series, query_id, f1, correct, suppressed

    def dump(fig: str, series: str, d: dict) -> None:
        for q, r in d.items():
            per_query.append([fig, series, q, f"{r['f1']:.6f}", int(r["correct"]), is_suppressed(r["pred"])])

    # ---------- 图 4.1 抑制率 ----------
    rows = []
    for name, tag in MODELS:
        b = load(f"{tag}_val_rag_strict_a0.0.jsonl")
        t = load(f"{tag}_val_edit_strict_a4.0.jsonl")
        qs = sorted(set(b) & set(t))
        if len(qs) < 300:
            continue
        sup_b = 100 * np.mean([is_suppressed(b[q]["pred"]) for q in qs])
        sup_t = 100 * np.mean([is_suppressed(t[q]["pred"]) for q in qs])
        dF1 = 100 * np.mean([t[q]["f1"] - b[q]["f1"] for q in qs])
        dC = 100 * np.mean([t[q]["correct"] - b[q]["correct"] for q in qs])
        rows.append([name, tag, "val", len(qs), round(sup_b, 2), round(sup_t, 2),
                     round(100 * np.mean([b[q]["f1"] for q in qs]), 2),
                     round(100 * np.mean([t[q]["f1"] for q in qs]), 2),
                     round(dF1, 2), round(dC, 2)])
        dump("suppression", f"{tag}|rag", b)
        dump("suppression", f"{tag}|edit_a4", t)
    with (data_dir / "fig_suppression.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "tag", "split", "n", "suppression_base", "suppression_edit",
                    "base_f1", "edit_f1", "dF1", "dcorrect"])
        w.writerows(rows)

    # ---------- 图 4.2 噪声扫描 ----------
    rows = []
    for n in [1, 2, 3, 5, 9]:
        b = load(f"qwen25_7b_inst_sweep_n{n}_rag_strict_a0.0.jsonl")
        t = load(f"qwen25_7b_inst_sweep_n{n}_edit_strict_a4.0.jsonl")
        if not b or not t:
            continue
        d, lo, hi, p, nq, bf, tf = boot_ci(b, t)
        rows.append([n, nq, round(bf, 2), round(tf, 2), round(d, 2), round(lo, 2), round(hi, 2), round(p, 4)])
        dump("noise", f"n{n}|rag", b)
        dump("noise", f"n{n}|edit_a4", t)
    with (data_dir / "fig_noise.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n_passages", "n_queries", "base_f1", "edit_f1", "dF1", "ci_lo", "ci_hi", "p_le0"])
        w.writerows(rows)

    # ---------- 图 4.3 方向 ----------
    rows = []
    for name, tag in MODELS[:4]:
        base = load(f"{tag}_val_rag_strict_a0.0.jsonl")
        for dname, prefix in DIRECTIONS:
            t = load(f"{tag}_{prefix}val_edit_strict_a4.0.jsonl")
            if not base or not t:
                continue
            d, lo, hi, p, nq, bf, tf = boot_ci(base, t)
            rows.append([name, tag, dname, nq, round(bf, 2), round(tf, 2), round(d, 2),
                         round(lo, 2), round(hi, 2), round(p, 4)])
            dump("direction", f"{tag}|{dname}", t)
        dump("direction", f"{tag}|base", base)
    with (data_dir / "fig_direction.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "tag", "direction", "n_queries", "base_f1", "treat_f1",
                    "dF1", "ci_lo", "ci_hi", "p_le0"])
        w.writerows(rows)

    # ---------- 图 4.4 靶点 ----------
    base = load("qwen25_7b_inst_val_rag_strict_a0.0.jsonl")
    rows = []
    for norm in NORMS:
        for hs in HEADSETS:
            f = find(f"qwen25_7b_inst_k20{hs}_nm{norm}_val_edit_strict_a*.jsonl")
            if not f:
                continue
            t = load(f)
            d, lo, hi, p, nq, bf, tf = boot_ci(base, t)
            rows.append([norm, hs, nq, round(bf, 2), round(tf, 2), round(d, 2),
                         round(lo, 2), round(hi, 2), round(p, 4)])
            dump("targets", f"{norm}|{hs}", t)
    dump("targets", "base", base)
    with (data_dir / "fig_targets.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["norm", "headset", "n_queries", "base_f1", "treat_f1",
                    "dF1", "ci_lo", "ci_hi", "p_le0"])
        w.writerows(rows)

    # ---------- 逐查询明细 ----------
    with (data_dir / "per_query_f1.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["figure", "series", "query_id", "f1", "correct", "suppressed"])
        w.writerows(per_query)

    print(f"[save] {data_dir}")
    for p in sorted(data_dir.glob("*.csv")):
        print(f"  {p.name:24s} {p.stat().st_size/1024:8.1f} KB")


if __name__ == "__main__":
    main()
