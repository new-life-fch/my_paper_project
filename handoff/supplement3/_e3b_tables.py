"""E3b 表：两个条件 × 2 档。"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/root/autodl-tmp/my_paper_project/handoff/supplement")
from _common import load, paired, SC

ROOT = Path("/root/autodl-tmp/my_paper_project")
OUT = ROOT / "handoff/supplement3/tables"
P = ROOT / "ch4/results/probes"
TAG = "qwen25_7b_inst"
base = load(SC / f"{TAG}_val_rag_strict_a0.0.jsonl")
bottom = json.loads((P / f"{TAG}_k20_bottom.json").read_text())
bheads = set(map(tuple, bottom["heads"]))
auc = np.array(json.loads((P / f"{TAG}.json").read_text())["auc_matrix"])

CONDS = [("deep_sigma_matched", "k20_deep_sigma_matched", "k20deep_sigma_matched",
          "深层 19–27 内取 |σ−σ*| 最小 20 头，σ*=2.0659，并列按层小/头小"),
         ("mixed_sigma_matched_disjoint", "k20_mixed_sigma_matched_disjoint", "k20mixed_sigma_matched_disjoint",
          "全头剔除 bottom 20；等距 5 层(0,7,14,20,27)各取 |σ−σ*| 最小 4 头")]

rows = []
for cond, probe, pref, rule in CONDS:
    b = json.loads((P / f"{TAG}_{probe}.json").read_text())
    heads = set(map(tuple, b["heads"]))
    sig = list(b["sigmas"].values())
    a = np.array([auc[l][h] for l, h in heads])
    layers = sorted(set(l for l, _ in heads))
    for tau in ("71.5", "136.0"):
        f = sorted(SC.glob(f"{TAG}_{pref}_nm{tau}_val_edit_strict_a*.jsonl"))[-1]
        d = paired(base, load(f))
        alpha = float(f.stem.split("_a")[-1])
        rows.append([TAG, tau, cond, f"{d['diff']:.4f}", f"{d['ci_lo']:.4f}", f"{d['ci_hi']:.4f}",
                     d["n"], len(heads), f"{alpha:.4f}", f"{sum(sig):.4f}", f"{np.mean(sig):.4f}",
                     f"{a.mean():.4f}", f"{a.min():.4f}", f"{a.max():.4f}",
                     min(layers), max(layers), len(layers),
                     f"{np.mean([l/(27) for l, _ in heads]):.4f}",
                     len(heads & bheads), rule, "new"])
        print(f"{cond:32s} {tau:6s} {d['diff']:+.2f} [{d['ci_lo']:+.2f},{d['ci_hi']:+.2f}] "
              f"sum={sum(sig):.2f} layers={len(layers)} span={max(layers)-min(layers)}")

with (OUT / "t_layer_ctrl.tsv").open("w", encoding="utf-8") as f:
    f.write("model_key\ttau\tcondition\tdelta_f1\tci_lo\tci_hi\tn_query\tk\talpha\tsum_sigma\t"
            "sigma_mean\thead_auc_mean\thead_auc_min\thead_auc_max\tlayer_min\tlayer_max\t"
            "n_distinct_layers\trel_depth_mean\toverlap_with_bottom\trule\tnote\n")
    for r in rows:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# E3b: Qwen2.5-7B-Instruct val 545；两条件均为本轮新生成；"
            "sigma*=bottom 组 σ̄=2.0659，目标 Σσ=41.3177；mixed 组因等距层约束无法达到目标 σ，"
            "实际偏差见 00_verdict 第 4 条\n")
print("rows", len(rows))
