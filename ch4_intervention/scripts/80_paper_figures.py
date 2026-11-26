#!/usr/bin/env python
"""80_paper_figures.py — 第四章论文用图（英文标签，避免缺中文字体）

产出 results/figures/*.pdf：
  fig_suppression.pdf  抑制率 vs ΔF1（8 模型散点 + 拟合）
  fig_noise.pdf        噪声扫描：ΔF1 vs 总段数
  fig_targets.pdf      靶点消融（范数匹配 2×2 + ch3）
  fig_direction.pdf    方向消融（4 模型 × com/w/noise）
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import argparse

_ap = argparse.ArgumentParser()
_ap.add_argument("--scores", default="results/score", help="逐条打分 jsonl 所在目录")
_ap.add_argument("--out", default="results/figures", help="图输出目录")
_args = _ap.parse_args()

S = Path(_args.scores)
OUT = Path(_args.out)
OUT.mkdir(parents=True, exist_ok=True)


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
    return 100 * (t.mean() - b.mean()), 100 * np.percentile(d, 2.5), 100 * np.percentile(d, 97.5)


def fig_suppression():
    rows = [
        ("Llama-3.2-3B-Inst", "llama32_3b_inst", "val"),
        ("Llama-3.1-8B-Inst", "llama31_8b_inst", "val"),
        ("Qwen2.5-7B-Inst", "qwen25_7b_inst", "val"),
        ("Mistral-7B-Inst", "mistral_7b_inst", "val"),
        ("Llama-3.2-3B-base", "llama32_3b", "val"),
        ("Llama-3.1-8B-base", "llama31_8b", "val"),
        ("Mistral-7B-base", "mistral_7b", "val"),
        ("Qwen2.5-7B-base", "qwen25_7b", "val"),
    ]
    xs, ys, labels = [], [], []
    for name, tag, split in rows:
        b = load(f"{tag}_{split}_rag_strict_a0.0.jsonl")
        t = load(f"{tag}_{split}_edit_strict_a4.0.jsonl")
        qs = [q for q in b if q in t]
        if len(qs) < 300:
            continue
        sup = 100 * np.mean(
            [(not b[q]["pred"].strip()) or b[q]["pred"].strip().lower().startswith("unknown") for q in qs]
        )
        d = 100 * np.mean([t[q]["f1"] - b[q]["f1"] for q in qs])
        xs.append(sup)
        ys.append(d)
        labels.append(name)
    xs, ys = np.array(xs), np.array(ys)
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    ax.scatter(xs, ys, s=55, c="#2b6cb0", zorder=3)
    show = {"Qwen2.5-7B": (9, 1), "Llama-3.1-8B (b)": (-96, -4)}
    for x, y, l in zip(xs, ys, labels):
        short = l.replace("-Inst", "").replace("-base", " (b)")
        if short in show:
            ax.annotate(short, (x, y), textcoords="offset points", xytext=show[short], fontsize=7)
    k, b0 = np.polyfit(xs, ys, 1)
    grid = np.linspace(0, max(xs) * 1.1, 50)
    ax.plot(grid, k * grid + b0, "--", color="#c53030", lw=1.2)
    r = np.corrcoef(xs, ys)[0, 1]
    ax.text(0.03, 0.93, f"Pearson r = {r:.2f}  (n = {len(xs)})", transform=ax.transAxes, fontsize=9)
    ax.set_xlabel("Baseline suppression rate: empty or 'unknown' output (%)")
    ax.set_ylabel(r"$\Delta$F1 under intervention (pp)")
    ax.axhline(0, color="gray", lw=0.8, ls=":")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig_suppression.pdf"); fig.savefig(OUT / "fig_suppression.png", dpi=140)
    plt.close(fig)
    print("fig_suppression ok", len(xs))


def fig_noise():
    tag = "qwen25_7b_inst"
    ns, ds, los, his, basef1 = [], [], [], [], []
    for n in [1, 2, 3, 5, 9]:
        b = load(f"{tag}_sweep_n{n}_rag_strict_a0.0.jsonl")
        t = load(f"{tag}_sweep_n{n}_edit_strict_a4.0.jsonl")
        if not b or not t:
            continue
        d, lo, hi = boot_ci(b, t)
        ns.append(n)
        ds.append(d)
        los.append(lo)
        his.append(hi)
        basef1.append(100 * np.mean([b[q]["f1"] for q in b]))
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.errorbar(ns, ds, yerr=[np.array(ds) - los, np.array(his) - ds], marker="o", capsize=3, color="#2b6cb0")
    for n, bf in zip(ns, basef1):
        ax.annotate(f"{bf:.1f}", (n, 0.55), ha="center", fontsize=7, color="gray")
    ax.set_ylim(0, 5.4)
    ax.axhline(0, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("Number of passages (1 gold + k distractors)")
    ax.set_ylabel(r"$\Delta$F1 (pp), 95% CI")
    ax.set_xticks(ns)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig_noise.pdf"); fig.savefig(OUT / "fig_noise.png", dpi=140)
    plt.close(fig)
    print("fig_noise ok")


def fig_targets():
    tag = "qwen25_7b_inst"
    base = load(f"{tag}_val_rag_strict_a0.0.jsonl")

    def find(pat):
        hits = sorted(S.glob(pat))
        return str(hits[-1]) if hits else None

    cells = {
        ("71.5", "ch3"): find(f"{tag}_k20ch3_nm71.5_val_edit_strict_a*.jsonl"),
        ("71.5", "ch4"): find(f"{tag}_k20ch4_nm71.5_val_edit_strict_a*.jsonl"),
        ("71.5", "rand"): find(f"{tag}_k20rand_nm71.5_val_edit_strict_a*.jsonl"),
        ("71.5", "ch4+rdir"): find(f"{tag}_k20ch4rdir_nm71.5_val_edit_strict_a*.jsonl"),
        ("71.5", "rand+rdir"): find(f"{tag}_k20randrdir_nm71.5_val_edit_strict_a*.jsonl"),
        ("136.0", "ch3"): find(f"{tag}_k20ch3_nm136.0_val_edit_strict_a*.jsonl"),
        ("136.0", "ch4"): find(f"{tag}_k20ch4_nm136.0_val_edit_strict_a*.jsonl"),
        ("136.0", "rand"): find(f"{tag}_k20rand_nm136.0_val_edit_strict_a*.jsonl"),
        ("136.0", "ch4+rdir"): find(f"{tag}_k20ch4rdir_nm136.0_val_edit_strict_a*.jsonl"),
        ("136.0", "rand+rdir"): find(f"{tag}_k20randrdir_nm136.0_val_edit_strict_a*.jsonl"),
    }
    order = ["ch3", "ch4", "rand", "ch4+rdir", "rand+rdir"]
    colors = ["#c53030", "#2b6cb0", "#38a169", "#a0aec0", "#cbd5e0"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), sharey=True)
    for ax, norm in zip(axes, ["71.5", "136.0"]):
        vals, los, his = [], [], []
        for key in order:
            f = cells[(norm, key)]
            if not f:
                vals.append(0); los.append(0); his.append(0); continue
            d, lo, hi = boot_ci(base, load(Path(f).name))
            vals.append(d); los.append(d - lo); his.append(hi - d)
        ax.bar(range(len(order)), vals, yerr=[los, his], capsize=3, color=colors)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(["ch3", "ch4", "rand", "ch4\n+rdir", "rand\n+rdir"], fontsize=8)
        ax.axhline(0, color="gray", lw=0.8, ls=":")
        ax.set_title(f"total injection norm = {norm}", fontsize=9)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel(r"$\Delta$F1 (pp)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_targets.pdf"); fig.savefig(OUT / "fig_targets.png", dpi=140)
    plt.close(fig)
    print("fig_targets ok")


def fig_direction():
    models = [("3B-Inst", "llama32_3b_inst"), ("8B-Inst", "llama31_8b_inst"),
              ("Qwen-Inst", "qwen25_7b_inst"), ("Mistral-Inst", "mistral_7b_inst")]
    dirs = [("com", "", "#2b6cb0"), ("w", "wdir_", "#dd6b20"), ("noise", "noisedir_", "#38a169")]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    width = 0.26
    for j, (dname, prefix, color) in enumerate(dirs):
        xs, vals, errs = [], [], []
        for i, (_, tag) in enumerate(models):
            base = load(f"{tag}_val_rag_strict_a0.0.jsonl")
            t = load(f"{tag}_{prefix}val_edit_strict_a4.0.jsonl")
            if not base or not t:
                continue
            d, lo, hi = boot_ci(base, t)
            xs.append(i + (j - 1) * width)
            vals.append(d)
            errs.append([d - lo, hi - d])
        ax.bar(xs, vals, width=width, yerr=np.array(errs).T, capsize=2, label=dname, color=color)
    ax.axhline(0, color="gray", lw=0.8, ls=":")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([m[0] for m in models], fontsize=9)
    ax.set_ylabel(r"$\Delta$F1 (pp)")
    ax.legend(fontsize=8, ncol=3, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig_direction.pdf"); fig.savefig(OUT / "fig_direction.png", dpi=140)
    plt.close(fig)
    print("fig_direction ok")


if __name__ == "__main__":
    fig_suppression()
    fig_noise()
    fig_targets()
    fig_direction()
