"""E1：按 σ 选头的两个条件（E1a 高 AUC 池内 σ 最大；E1b 全体 σ 最大）。"""
import json
from pathlib import Path
import numpy as np

ROOT = Path("/root/autodl-tmp/my_paper_project")
D = ROOT / "ch4/data"
CACHE = ROOT / "handoff/supplement2/_cache"
TAG = "qwen25_7b_inst"


def load_labels(p):
    return {int(json.loads(l)["query_id"]): json.loads(l) for l in p.read_text().split("\n") if l.strip()}


lab = load_labels(D / "labels_train.jsonl")
z = np.load(D / "acts" / TAG / "train.npz")
id2row = {int(q): i for i, q in enumerate(z["query_ids"])}
rows = [id2row[q] for q in lab if q in id2row]
y = np.array([lab[q]["y"] for q in lab if q in id2row])
X = z["head"][rows].astype(np.float32)
n, L, H, hd = X.shape
V = X[y == 1].mean(0) - X[y == 0].mean(0)
V /= np.linalg.norm(V, axis=-1, keepdims=True) + 1e-8
S = np.einsum("nlhd,lhd->nlh", X, V).std(0)
np.save(CACHE / f"{TAG}_sigma_unfilt.npy", S.astype(np.float32))
np.save(CACHE / f"{TAG}_dirs_unfilt.npy", V.astype(np.float32))
auc = np.array(json.loads((ROOT / "ch4/results/probes" / f"{TAG}.json").read_text())["auc_matrix"])
med = float(np.median(auc))
print(f"rows={n} L={L} H={H} auc_median={med:.4f} sigma range=[{S.min():.4f},{S.max():.4f}]")

flatS = S.reshape(-1)
flatA = auc.reshape(-1)
pool = np.where(flatA > med)[0]
print("pool size", len(pool), f"({len(pool)/(L*H):.1%})")
sel_a = pool[np.argsort(-flatS[pool])[:20]]
sel_b = np.argsort(-flatS)[:20]
print("E1a heads:", [divmod(int(i), H) for i in sel_a])
print("E1b heads:", [divmod(int(i), H) for i in sel_b])
print("overlap:", len(set(sel_a.tolist()) & set(sel_b.tolist())))
print("E1a sum_sigma", float(flatS[sel_a].sum()), "E1b sum_sigma", float(flatS[sel_b].sum()))
print("E1a auc mean", float(flatA[sel_a].mean()), "min", float(flatA[sel_a].min()), "max", float(flatA[sel_a].max()))
print("E1b auc mean", float(flatA[sel_b].mean()), "min", float(flatA[sel_b].min()), "max", float(flatA[sel_b].max()))
print("pool auc range", float(flatA[pool].min()), float(flatA[pool].max()))


def write(name, sel):
    heads = [divmod(int(i), H) for i in sel]
    blob = {"tag": TAG, "K": 20, "heads": heads,
            "dirs": {f"{l},{h}": V[l, h].round(5).tolist() for l, h in heads},
            "sigmas": {f"{l},{h}": float(S[l, h]) for l, h in heads},
            "source": name, "auc_median": med}
    p = ROOT / "ch4/results/probes" / f"{TAG}_k20_{name}.json"
    p.write_text(json.dumps(blob))
    print("wrote", p.name)


write("sigmamax", sel_a)
write("sigmatop", sel_b)
json.dump({"auc_median": med, "pool_size": int(len(pool)),
           "e1a": [list(map(int, divmod(int(i), H))) for i in sel_a],
           "e1b": [list(map(int, divmod(int(i), H))) for i in sel_b],
           "sigma_sum_e1a": float(flatS[sel_a].sum()),
           "sigma_sum_e1b": float(flatS[sel_b].sum()),
           "overlap": len(set(sel_a.tolist()) & set(sel_b.tolist()))},
          open(CACHE / "e1_selection.json", "w"))
