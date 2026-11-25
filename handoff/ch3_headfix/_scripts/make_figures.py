#!/usr/bin/env python
"""make_figures.py — 第三章重算后的五张图（中文标注）

数据：_work/<tag>_readers.json（四读出器 val/test AUC、逐层 resid AUC、逐头 val AUC）
      results/significance_summary_q1500.json（CI 与 q 值）
输出：figures/ch3-readers.pdf  ch3-forest.pdf  ch3-depth.pdf  ch3-grid.pdf  ch3-pair.pdf
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({"font.size": 10, "axes.labelsize": 10.5, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 8.5})

HERE = Path(__file__).resolve().parent.parent
WORK = HERE / "_work"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
RES = Path("/root/autodl-tmp/my_paper_project/results")

ORDER = ["llama32_3b", "llama32_3b_instruct", "llama31_8b", "llama31_8b_instruct",
         "mistral_7b", "mistral_7b_instruct", "qwen25_7b", "qwen25_7b_instruct"]
SHORT = {"llama32_3b": "L3.2-3B", "llama32_3b_instruct": "L3.2-3B-I",
         "llama31_8b": "L3.1-8B", "llama31_8b_instruct": "L3.1-8B-I",
         "mistral_7b": "Mis-7B", "mistral_7b_instruct": "Mis-7B-I",
         "qwen25_7b": "Qw2.5-7B", "qwen25_7b_instruct": "Qw2.5-7B-I"}
READERS = [("zeroshot", "零样本判读"), ("final", "末层表示探针"),
           ("bestres", "最佳残差层探针"), ("attn", "头级探针")]


def load_readers():
    out = {}
    for t in ORDER:
        p = WORK / f"{t}_readers.json"
        if p.exists():
            out[t] = json.loads(p.read_text())
    return out


def load_sig():
    p = RES / "significance_summary_q1500.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _ci(tag, key):
    f = RES / f"significance_{tag}_q1500.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    if not d:
        return None
    kmap = {"zeroshot": "judge", "final": "final", "bestres": "best_resid", "attn": "attn"}
    return d[0]["auc"][kmap[key]]["ci95"]


def fig_readers(R, S):
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    x = np.arange(len(R)); w = 0.2
    colors = ["#a0aec0", "#718096", "#dd6b20", "#2b6cb0"]
    for j, (key, label) in enumerate(READERS):
        vals, errs = [], []
        for t in R:
            v = 100 * R[t]["readers"][key]["test"]
            ci = _ci(t, key)
            vals.append(v)
            errs.append([v - 100 * ci[0], 100 * ci[1] - v] if ci else [0, 0])
        ax.bar(x + (j - 1.5) * w, vals, w, label=label, color=colors[j], yerr=np.array(errs).T,
               capsize=1.5, error_kw={"elinewidth": 0.8})
    ax.set_xticks(x); ax.set_xticklabels([SHORT[t] for t in R], rotation=20, ha="right")
    ax.set_ylabel("测试 AUC ×100")
    ax.set_ylim(50, 76)
    ax.axhline(50, color="gray", lw=0.7, ls=":")
    ax.legend(ncol=4, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG / "ch3-readers.pdf"); plt.close(fig)
    print("ch3-readers ok")


def fig_forest(S):
    e = S["edges"]["attn-final"]["per_model"]
    labels, means, los, his, qs = [], [], [], [], []
    for m in e:
        labels.append(SHORT.get(m["tag"], m["tag"]))
        means.append(100 * m["mean"]); los.append(100 * m["ci95"][0]); his.append(100 * m["ci95"][1])
        qs.append(m["q_bh"])
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    y = np.arange(len(labels))[::-1]
    ax.errorbar(means, y, xerr=[np.array(means) - los, np.array(his) - means],
                fmt="o", capsize=3, color="#2b6cb0")
    ax.axvline(0, color="#c53030", lw=1, ls="--")
    for yy, q in zip(y, qs):
        txt = f"q={q:.4f}" if q >= 1e-4 else "q<1e-4"
        ax.annotate(txt, xy=(0.985, yy), xycoords=("axes fraction", "data"),
                    fontsize=7.5, va="center", ha="right")
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlabel("头级探针 - 末层表示探针（测试 AUC 差值 ×100，95% CI）")
    ax.set_xlim(-2, max(his) * 1.30)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout(); fig.savefig(FIG / "ch3-forest.pdf"); plt.close(fig)
    print("ch3-forest ok")


def fig_depth(R):
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 4.4), sharey=True)
    for ax, t in zip(axes.flat, R):
        r = R[t]
        ta = 100 * np.array(r["resid_layer_test_auc"])
        L = len(ta)
        xs = np.arange(L)
        sel = int(r["readers"]["bestres"]["layer"])
        ax.axhline(100 * r["readers"]["final"]["test"], color="#718096", ls=":", lw=1,
                   label="末层表示探针")
        ax.axhline(100 * r["readers"]["attn"]["test"], color="#dd6b20", ls="--", lw=1,
                   label="头级探针")
        ax.plot(xs, ta, marker="o", ms=2.5, lw=1, color="#2b6cb0", label="残差流逐层探针")
        ax.plot([sel], [ta[sel]], marker="*", ms=10, color="#c53030", ls="none",
                label="验证集选出的最佳层")
        ax.set_title(f"{SHORT[t]}（选出 L{sel}，测试 {ta[sel]:.1f}）", fontsize=8.5)
        ax.grid(alpha=0.2)
    for ax in axes[1]:
        ax.set_xlabel("层号")
    for ax in axes[:, 0]:
        ax.set_ylabel("残差流探针 测试 AUC ×100")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.tight_layout(rect=[0.03, 0.10, 1, 1])
    fig.legend(h, l, fontsize=8, frameon=False, ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, 0.005))
    fig.savefig(FIG / "ch3-depth.pdf"); plt.close(fig)
    print("ch3-depth ok")


def fig_grid(R, tag="llama32_3b"):
    r = R[tag]
    L, H = r["n_layers"], r["n_heads_per_layer"]
    M = 100 * np.array(r["head_val_auc"]).reshape(L, H)
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    im = ax.imshow(M, aspect="auto", cmap="viridis", vmin=50, vmax=max(70, M.max()))
    sel = r["selected_top20"]
    for s in sel:
        l, h = divmod(s, H)
        ax.plot(h, l, marker="o", mfc="none", mec="white", ms=6, mew=1.2)
    ax.set_xlabel("查询头编号"); ax.set_ylabel("层号")
    cb = fig.colorbar(im, ax=ax); cb.set_label("验证集 AUC ×100")
    fig.tight_layout(); fig.savefig(FIG / "ch3-grid.pdf"); plt.close(fig)
    print("ch3-grid ok")


def fig_pair(R):
    """哑铃图：每个模型一行，左点=末层表示探针，右点=头级探针。"""
    order = sorted(R, key=lambda t: R[t]["readers"]["attn"]["test"])
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for i, t in enumerate(order):
        r = R[t]
        a = 100 * r["readers"]["final"]["test"]
        b = 100 * r["readers"]["attn"]["test"]
        ax.plot([a, b], [i, i], "-", lw=1.2, color="#a0aec0", zorder=1)
        ax.plot([a], [i], "o", ms=5, color="#718096", zorder=2)
        ax.plot([b], [i], "o", ms=5, color="#2b6cb0", zorder=2)
        ax.annotate(f"+{b - a:.2f}", (max(a, b) + 0.4, i), fontsize=7.5, va="center", color="#2b6cb0")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([SHORT[t] for t in order])
    ax.set_xlabel("测试 AUC ×100")
    ax.set_xlim(52, 75)
    ax.grid(axis="x", alpha=0.25)
    ax.plot([], [], "o", color="#718096", label="末层表示探针")
    ax.plot([], [], "o", color="#2b6cb0", label="头级探针")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(FIG / "ch3-pair.pdf"); plt.close(fig)
    print("ch3-pair ok")


if __name__ == "__main__":
    R = load_readers()
    S = load_sig()
    print(f"models with data: {len(R)}")
    fig_readers(R, S)
    fig_forest(S)
    fig_depth(R)
    fig_grid(R)
    fig_pair(R)
