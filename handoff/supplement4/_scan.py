"""E4.0 可行性扫描 + 8 模型逐层 σ 统计。"""
import json
from pathlib import Path
import numpy as np

ROOT = Path("/root/autodl-tmp/my_paper_project")
D = ROOT / "ch4/data"
CACHE = ROOT / "handoff/supplement4/_cache"
OUT = ROOT / "handoff/supplement4/tables"
TAGS = ["llama32_3b", "llama32_3b_inst", "llama31_8b", "llama31_8b_inst",
        "mistral_7b", "mistral_7b_inst", "qwen25_7b", "qwen25_7b_inst"]
KEY = {"llama32_3b": "llama32_3b", "llama32_3b_inst": "llama32_3b_inst",
       "llama31_8b": "llama31_8b", "llama31_8b_inst": "llama31_8b_inst",
       "mistral_7b": "mistral7b", "mistral_7b_inst": "mistral7b_inst",
       "qwen25_7b": "qwen25_7b", "qwen25_7b_inst": "qwen25_7b_inst"}


def load_labels(p):
    return {int(json.loads(l)["query_id"]): json.loads(l) for l in p.read_text().split("\n") if l.strip()}


lab = load_labels(D / "labels_train.jsonl")
rows = []
for tag in TAGS:
    z = np.load(D / "acts" / tag / "train.npz")
    id2row = {int(q): i for i, q in enumerate(z["query_ids"])}
    idx = [id2row[q] for q in lab if q in id2row]
    y = np.array([lab[q]["y"] for q in lab if q in id2row])
    X = z["head"][idx].astype(np.float32)
    n, L, H, hd = X.shape
    V = X[y == 1].mean(0) - X[y == 0].mean(0)
    V /= np.linalg.norm(V, axis=-1, keepdims=True) + 1e-8
    S = np.einsum("nlhd,lhd->nlh", X, V).std(0)
    np.save(CACHE / f"{tag}_sigma.npy", S.astype(np.float32))
    np.save(CACHE / f"{tag}_dirs.npy", V.astype(np.float32))
    for l in range(L):
        s = S[l]
        rows.append([KEY[tag], l, H, f"{s.min():.4f}", f"{np.median(s):.4f}", f"{s.max():.4f}",
                     int(((s >= 1.8) & (s <= 2.3)).sum()), "NA"])
    flat = S.reshape(-1)
    q = np.percentile(flat, [10, 25, 50, 75, 90])
    print(f"{tag}: L={L} H={H} rows={n} sigma pct10/25/50/75/90 = {[round(x,2) for x in q]}")
    del X, V, S

with (OUT / "t_layer_sigma_scan.tsv").open("w", encoding="utf-8") as f:
    f.write("model_key\tlayer\tn_heads\tsigma_min\tsigma_median\tsigma_max\tn_in_band_1p8_2p3\tnote\n")
    for r in rows:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# E4.0: 8 模型逐层 σ 统计；σ=训练集沿逐头 com 方向投影的标准差（全行集）；"
            "band=[1.8,2.3] 为 bottom 组 σ 的主要区间\n")
print("rows", len(rows))
