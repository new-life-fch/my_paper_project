"""E3b：同尺度、层段受控的两个条件。
A: 深层池(19..27)内取 |σ−σ*| 最小的 20 头，σ*=bottom 组 σ̄=2.0659。
B: 全头剔除 bottom 20 头；等距 5 层，每层取 |σ−σ*| 最小的 4 头，不足则向相邻层补。
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path("/root/autodl-tmp/my_paper_project")
CACHE = ROOT / "handoff/supplement2/_cache"
OUT = ROOT / "handoff/supplement3/_cache"
OUT.mkdir(parents=True, exist_ok=True)
TAG = "qwen25_7b_inst"
S = np.load(CACHE / f"{TAG}_sigma_unfilt.npy")
V = np.load(CACHE / f"{TAG}_dirs_unfilt.npy")
L, H = S.shape
bottom = json.loads((ROOT / f"ch4/results/probes/{TAG}_k20_bottom.json").read_text())
bheads = [tuple(h) for h in bottom["heads"]]
sigma_star = float(np.mean(list(bottom["sigmas"].values())))
print(f"sigma* = {sigma_star:.4f}, bottom sum = {sum(bottom['sigmas'].values()):.4f}")
TARGET = float(sum(bottom["sigmas"].values()))

# ---- A ----
pool_a = [(abs(float(S[l, h]) - sigma_star), l, h) for l in range(19, L) for h in range(H)]
pool_a.sort(key=lambda t: (t[0], t[1], t[2]))
sel_a = [(l, h) for _, l, h in pool_a[:20]]
sum_a = float(sum(S[l, h] for l, h in sel_a))
print("A layers", sorted(set(l for l, h in sel_a)), "sum", round(sum_a, 4),
      f"dev {abs(sum_a-TARGET)/TARGET:.2%}")

# ---- B ----
banned = set(bheads)
layers = [int(round(x)) for x in np.linspace(0, L - 1, 5)]
layers = sorted(set(layers))
print("B target layers", layers)
sel_b = []
per_layer = {}
for l in layers:
    cand = sorted([h for h in range(H) if (l, h) not in banned],
                  key=lambda h: (abs(float(S[l, h]) - sigma_star), h))
    take = cand[:4]
    per_layer[l] = take
    sel_b += [(l, h) for h in take]
# 不足 4 个的层，向相邻层补（相邻层可提供最多 4 个的余量）
def count(l):
    return len(per_layer.get(l, []))
for l in layers:
    need = 4 - count(l)
    if need <= 0:
        continue
    for d in range(1, L):
        for nb in (l - d, l + d):
            if 0 <= nb < L and nb not in per_layer:
                cand = sorted([h for h in range(H) if (nb, h) not in banned],
                              key=lambda h: (abs(float(S[nb, h]) - sigma_star), h))
                take = cand[:need]
                per_layer[nb] = take
                sel_b += [(nb, h) for h in take]
                need -= len(take)
                if need <= 0:
                    break
        if need <= 0:
            break
sel_b = sorted(set(sel_b))
sum_b = float(sum(S[l, h] for l, h in sel_b))
lay_b = sorted(set(l for l, h in sel_b))
print("B selected", len(sel_b), "layers", lay_b, "n_layers", len(lay_b),
      "span", max(lay_b) - min(lay_b), "sum", round(sum_b, 4), f"dev {abs(sum_b-TARGET)/TARGET:.2%}")


def write(name, sel):
    blob = {"tag": TAG, "K": len(sel), "heads": [list(map(int, x)) for x in sel],
            "dirs": {f"{l},{h}": V[l, h].round(5).tolist() for l, h in sel},
            "sigmas": {f"{l},{h}": float(S[l, h]) for l, h in sel},
            "sigma_star": sigma_star, "target_sum": TARGET}
    p = ROOT / "ch4/results/probes" / f"{TAG}_k20_{name}.json"
    p.write_text(json.dumps(blob))
    print("wrote", p.name)


write("deep_sigma_matched", sel_a)
write("mixed_sigma_matched_disjoint", sel_b)
json.dump({"sigma_star": sigma_star, "target_sum": TARGET,
           "A": {"heads": [list(map(int, x)) for x in sel_a], "sum": sum_a},
           "B": {"heads": [list(map(int, x)) for x in sel_b], "sum": sum_b, "layers": lay_b}},
          open(OUT / "e3b_selection.json", "w"))
