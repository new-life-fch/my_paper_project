"""K4 对齐检查：只读已有打分文件复算测试集 ΔF1 与抑制率-增益相关。"""
import json, sys
from pathlib import Path
import numpy as np

SC = Path("ch4/results/score")
TAGS_TEST = ["qwen25_7b_inst", "llama31_8b_inst", "mistral_7b_inst"]
TAGS8 = ["llama32_3b", "llama32_3b_inst", "llama31_8b", "llama31_8b_inst",
         "mistral_7b", "mistral_7b_inst", "qwen25_7b", "qwen25_7b_inst"]


def load(p):
    d = {}
    for line in Path(p).read_text(encoding="utf-8").split("\n"):
        if line.strip():
            r = json.loads(line)
            d[int(r["query_id"])] = r
    return d


def boot_delta(base, treat, n=5000, seed=2025):
    qs = sorted(set(base) & set(treat))
    b = np.array([base[q]["f1"] for q in qs]); t = np.array([treat[q]["f1"] for q in qs])
    rng = np.random.default_rng(seed)
    m = len(qs)
    d = np.array([t[(i := rng.integers(0, m, m))].mean() - b[i].mean() for _ in range(n)])
    return 100 * (t.mean() - b.mean()), 100 * np.percentile(d, 2.5), 100 * np.percentile(d, 97.5), len(qs)


print("== K4-1a 测试集 ΔF1（3 模型）==")
for tag in TAGS_TEST:
    b = load(SC / f"{tag}_test_rag_strict_a4.0.jsonl") if (SC / f"{tag}_test_rag_strict_a4.0.jsonl").exists() \
        else load(SC / f"{tag}_test_rag_strict_a0.0.jsonl")
    t = load(SC / f"{tag}_test_edit_strict_a4.0.jsonl")
    m, lo, hi, n = boot_delta(b, t)
    print(f"{tag:20s} dF1={m:+.4f} [{lo:+.4f},{hi:+.4f}] n={n}")

print("\n== K4-1b 抑制率 vs ΔF1 相关（8 模型，验证集）==")
sup, dlt = [], []
for tag in TAGS8:
    b = load(SC / f"{tag}_val_rag_strict_a0.0.jsonl")
    t = load(SC / f"{tag}_val_edit_strict_a4.0.jsonl")
    qs = sorted(set(b) & set(t))
    s = 100 * np.mean([b[q]["pred"].strip().lower() in ("", "unknown") for q in qs])
    d = 100 * np.mean([t[q]["f1"] - b[q]["f1"] for q in qs])
    sup.append(s); dlt.append(d)
    print(f"{tag:20s} supp={s:.2f}% dF1={d:+.2f}")
r = np.corrcoef(sup, dlt)[0, 1]
print(f"Pearson r = {r:.4f} (paper: 0.96)")
