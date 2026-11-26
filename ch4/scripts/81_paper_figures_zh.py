#!/usr/bin/env python
"""81_paper_figures_zh.py — 第四章论文用图（中文标签版）

与 80_paper_figures.py 数据完全一致，只把标签换成中文，字体用文泉驿正黑。
产出 results/figures_zh/*.pdf 与 *.png。
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11.5,
                     "xtick.labelsize": 10.5, "ytick.labelsize": 10.5, "legend.fontsize": 9.5})

import argparse

_ap = argparse.ArgumentParser()
_ap.add_argument("--scores", default="results/score", help="逐条打分 jsonl 所在目录")
_ap.add_argument("--out", default="results/figures_zh", help="图输出目录")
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
        ("Llama-3.2-3B（指令）", "llama32_3b_inst", "val"),
        ("Llama-3.1-8B（指令）", "llama31_8b_inst", "val"),
        ("Qwen2.5-7B（指令）", "qwen25_7b_inst", "val"),
        ("Mistral-7B（指令）", "mistral_7b_inst", "val"),
        ("Llama-3.2-3B（基座）", "llama32_3b", "val"),
        ("Llama-3.1-8B（基座）", "llama31_8b", "val"),
        ("Mistral-7B（基座）", "mistral_7b", "val"),
        ("Qwen2.5-7B（基座）", "qwen25_7b", "val"),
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
    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.scatter(xs, ys, s=55, c="#2b6cb0", zorder=3)
    k, b0 = np.polyfit(xs, ys, 1)
    grid = np.linspace(0, max(xs) * 1.1, 50)
    ax.plot(grid, k * grid + b0, "--", color="#c53030", lw=1.2)
    r = np.corrcoef(xs, ys)[0, 1]
    ax.text(0.03, 0.93, f"Pearson r = {r:.2f}（n = {len(xs)}）", transform=ax.transAxes, fontsize=11)
    show = {"Qwen2.5-7B（指令）": (10, 1), "Llama-3.1-8B（基座）": (-120, -4)}
    for x, y, l in zip(xs, ys, labels):
        if l in show:
            ax.annotate(l, (x, y), textcoords="offset points", xytext=show[l], fontsize=9.5)
    ax.set_xlabel("基线输出抑制率（空输出或 unknown，%）", fontsize=10.5)
    ax.set_ylabel("干预后 F1 变化（百分点）")
    ax.axhline(0, color="gray", lw=0.8, ls=":")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig_suppression_zh.pdf")
    fig.savefig(OUT / "fig_suppression_zh.png", dpi=140)
    plt.close(fig)
    print("zh suppression ok")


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
    fig, ax = plt.subplots(figsize=(5.8, 3.7))
    ax.errorbar(ns, ds, yerr=[np.array(ds) - los, np.array(his) - ds], marker="o", capsize=3, color="#2b6cb0")
    for n, bf in zip(ns, basef1):
        ax.annotate(f"{bf:.1f}", (n, 0.55), ha="center", fontsize=10, color="gray")
    ax.text(0.015, 0.055, "灰色数字为对应基线 F1", transform=ax.transAxes, fontsize=9, color="gray")
    ax.set_ylim(0, 5.4)
    ax.set_xlabel("上下文段数（1 个金标段 + 其余干扰段）")
    ax.set_ylabel("ΔF1（百分点，95% 置信区间）")
    ax.set_xticks(ns)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig_noise_zh.pdf")
    fig.savefig(OUT / "fig_noise_zh.png", dpi=140)
    plt.close(fig)
    print("zh noise ok")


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
    labels = ["第3章\n相关性头", "第4章\n依从性头", "随机头", "第4章头\n+随机方向", "随机头\n+随机方向"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.5), sharey=True)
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
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.axhline(0, color="gray", lw=0.8, ls=":")
        ax.set_title(f"总注入范数 = {norm}", fontsize=11)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("ΔF1（百分点）")
    fig.tight_layout()
    fig.savefig(OUT / "fig_targets_zh.pdf")
    fig.savefig(OUT / "fig_targets_zh.png", dpi=140)
    plt.close(fig)
    print("zh targets ok")


def fig_direction():
    models = [("3B-指令", "llama32_3b_inst"), ("8B-指令", "llama31_8b_inst"),
              ("Qwen-指令", "qwen25_7b_inst"), ("Mistral-指令", "mistral_7b_inst")]
    dirs = [("质心差", "", "#2b6cb0"), ("探针法向", "wdir_", "#dd6b20"), ("干净-噪声", "noisedir_", "#38a169")]
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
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
    ax.set_xticklabels([m[0] for m in models], fontsize=10)
    ax.set_ylabel("ΔF1（百分点）")
    ax.legend(fontsize=9.5, ncol=3, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig_direction_zh.pdf")
    fig.savefig(OUT / "fig_direction_zh.png", dpi=140)
    plt.close(fig)
    print("zh direction ok")


if __name__ == "__main__":
    fig_suppression()
    fig_noise()
    fig_targets()
    fig_direction()
