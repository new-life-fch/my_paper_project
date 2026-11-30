"""T2：Llama-3.2-3B-Instruct 测试集评估（与其它三个模型同口径）。"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load, SC

base = load(SC / "llama32_3b_inst_test_rag_strict_a4.0.jsonl")
edit = load(SC / "llama32_3b_inst_test_edit_strict_a4.0.jsonl")
qs = sorted(set(base) & set(edit))
rng = np.random.default_rng(2025)
m = len(qs)
rows = []
for metric in ("f1", "em", "correct"):
    b = np.array([base[q][metric] for q in qs], float)
    t = np.array([edit[q][metric] for q in qs], float)
    d = t - b
    boot = np.array([d[(i := rng.integers(0, m, m))].mean() for _ in range(5000)])
    pt, lo, hi = 100 * d.mean(), 100 * np.percentile(boot, 2.5), 100 * np.percentile(boot, 97.5)
    rows.append((metric, 100 * b.mean(), 100 * t.mean(), pt, lo, hi, m))
    print(f"{metric:8s} base={100*b.mean():.2f} edit={100*t.mean():.2f} delta={pt:+.2f} [{lo:+.2f},{hi:+.2f}] n={m}")

with (Path(__file__).resolve().parent / "ch4/t_test4.tsv").open("w", encoding="utf-8") as f:
    f.write("model_key\tmetric\tbase\tedit\tdelta\tci_lo\tci_hi\tn_query\n")
    for r in rows:
        f.write(f"llama32_3b_inst\t{r[0]}\t{r[1]:.4f}\t{r[2]:.4f}\t{r[3]:.4f}\t{r[4]:.4f}\t{r[5]:.4f}\t{r[6]}\n")
    f.write("# T2: Llama-3.2-3B-Instruct test 2790 可答；α=4, K=32，配对自助 B=5000 seed=2025；"
            "单位：百分点\n")
print("saved")
