"""计算全部 L×H 个头的 com 方向与 σ（训练集投影标准差）。"""
import json
from pathlib import Path
import numpy as np

ROOT = Path("/root/autodl-tmp/my_paper_project")
D = ROOT / "ch4/data"
OUT = ROOT / "handoff/supplement2/_cache"
TAG = "qwen25_7b_inst"


def load_labels(p):
    out = {}
    for line in p.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            r = json.loads(line)
            out[int(r["query_id"])] = r
    return out


lab = load_labels(D / "labels_train.jsonl")
z = np.load(D / "acts" / TAG / "train.npz")
id2row = {int(q): i for i, q in enumerate(z["query_ids"])}
idx = [id2row[q] for q in lab if q in id2row]
y = np.array([lab[q]["y"] for q in lab if q in id2row])
X = z["head"][idx].astype(np.float32)
n, L, H, hd = X.shape
print("train rows", n, "L,H,hd", L, H, hd)
V = X[y == 1].mean(0) - X[y == 0].mean(0)
V /= np.linalg.norm(V, axis=-1, keepdims=True) + 1e-8
proj = np.einsum("nlhd,lhd->nlh", X, V)
sigma = proj.std(0)
np.save(OUT / f"{TAG}_sigma.npy", sigma.astype(np.float32))
np.save(OUT / f"{TAG}_dirs.npy", V.astype(np.float32))
probes = json.loads((ROOT / "ch4/results/probes" / f"{TAG}.json").read_text())
auc = np.array(probes["auc_matrix"], dtype=np.float32)
print("auc median", float(np.median(auc)), "sigma range", float(sigma.min()), float(sigma.max()))
json.dump({"L": L, "H": H, "auc_median": float(np.median(auc))}, open(OUT / f"{TAG}_meta.json", "w"))
# 校验：与已有 k20_ch4 头文件的 sigmas 对比
b = json.loads((ROOT / f"ch4/results/probes/{TAG}_k20_ch4.json").read_text())
diffs = []
for k, s in b["sigmas"].items():
    l, h = map(int, k.split(","))
    diffs.append(abs(s - sigma[l, h]))
print("max |sigma_calc - stored| =", max(diffs), "sum stored", sum(b["sigmas"].values()))
