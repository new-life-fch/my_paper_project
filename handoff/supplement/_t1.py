"""T1/T7：靶点消融 7 条件 × 2 注入量 的汇总表（含 α、σ、头 AUC 分布、层分布）。"""
import json
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load, find, paired, PROBES, SC

ROOT = Path("/root/autodl-tmp/my_paper_project/handoff/supplement")
CONDS = [
    ("ch4_heads", "k20ch4", "k20_ch4"),
    ("ch3_heads", "k20ch3", "k20_ch3"),
    ("random_heads", "k20rand", "k20_rand"),
    ("ch4_heads_random_dir", "k20ch4rdir", "k20_ch4_rdir"),
    ("random_heads_random_dir", "k20randrdir", "k20_rand_rdir"),
    ("bottom_heads", "k20bottom", "k20_bottom"),
    ("random_early_heads", "k20randearly", "k20_randearly"),
]
MODELS = {"qwen25_7b_inst": "qwen25_7b_inst", "llama31_8b_inst": "llama31_8b_inst"}


def head_meta(tag, probe_key):
    p = json.loads((PROBES / f"{tag}_{probe_key}.json").read_text())
    heads = [tuple(h) for h in p["heads"]]
    L = 28 if "qwen" in tag else 32
    H = 28 if "qwen" in tag else 32
    auc = json.loads((PROBES / f"{tag}.json").read_text())["auc_matrix"]
    a = np.array([auc[l][h] for l, h in heads])
    top32 = json.loads((PROBES / f"{tag}.json").read_text())["topk"]["32"]
    top32 = set(map(tuple, top32))
    depths = [l / (L - 1) for l, h in heads]
    sig = np.array(list(p["sigmas"].values()))
    return dict(K=len(heads), alpha=None, sigma_mean=float(sig.mean()),
                auc_mean=float(a.mean()), auc_med=float(np.median(a)), auc_min=float(a.min()),
                auc_max=float(a.max()), layer_min=int(min(l for l, _ in heads)),
                layer_max=int(max(l for l, _ in heads)), depth=float(np.mean(depths)),
                overlap=len(set(heads) & top32), seed=p.get("seed"))


def run_collect(tag, tau):
    base = load(SC / f"{tag}_val_rag_strict_a0.0.jsonl")
    rows = []
    for cond, prefix, probe_key in CONDS:
        f = find(f"{tag}_{prefix}_nm{tau}_val_edit_strict_a*.jsonl")
        if f is None:
            print("missing", tag, cond, tau); continue
        alpha = float(f.stem.split("_a")[-1])
        t = load(f)
        d = paired(base, t)
        m = head_meta(tag, probe_key)
        rows.append([tag, tau, cond, f"{d['diff']:.4f}", f"{d['ci_lo']:.4f}", f"{d['ci_hi']:.4f}",
                     d["n"], m["K"], f"{alpha:.4f}", f"{m['sigma_mean']:.4f}",
                     f"{m['auc_mean']:.4f}", f"{m['auc_med']:.4f}", f"{m['auc_min']:.4f}",
                     f"{m['auc_max']:.4f}", m["layer_min"], m["layer_max"], f"{m['depth']:.4f}",
                     m["overlap"], m["seed"] if m["seed"] is not None else "NA",
                     "new" if cond in ("bottom_heads", "random_early_heads") else "existing"])
    return rows


def run_model(tag, out_name):
    rows_all = []
    for tau in ("71.5", "136.0"):
        rows_all += run_collect(tag, tau)
    with (ROOT / "ch4" / out_name).open("w", encoding="utf-8") as fh:
        fh.write("model_key\ttau\tcondition\tdelta_f1\tci_lo\tci_hi\tn_query\tk\talpha\tsigma_mean\t"
                 "head_auc_mean\thead_auc_med\thead_auc_min\thead_auc_max\tlayer_min\tlayer_max\t"
                 "rel_depth_mean\toverlap_top32\tseed\tnote\n")
        for r in rows_all:
            fh.write("\t".join(str(x) for x in r) + "\n")
        fh.write("# 7 条件 × 2 注入量；delta_f1 为验证集配对自助 B=5000, seed=2025；"
                 "existing=沿用旧分数，new=本轮新生成；alpha 为按总注入范数反解后的实际值\n")
    print("wrote", out_name, len(rows_all))


if __name__ == "__main__":
    run_model("qwen25_7b_inst", "t_target_ext.tsv")
    run_model("llama31_8b_inst", "t_target_repl.tsv")
