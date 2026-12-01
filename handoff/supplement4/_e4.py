"""E4a/E4b 选头：按 bottom 的 σ 轮廓 T 逐一最近邻匹配。"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp/my_paper_project")
CACHE = ROOT / "handoff/supplement4/_cache"
OUT = ROOT / "handoff/supplement4/_cache"
TAG = "qwen25_7b_inst"
S = np.load(CACHE / f"{TAG}_sigma.npy")
V = np.load(CACHE / f"{TAG}_dirs.npy")
L, H = S.shape
P = ROOT / "ch4/results/probes"
bottom = json.loads((P / f"{TAG}_k20_bottom.json").read_text())
bheads = [tuple(h) for h in bottom["heads"]]
T = np.array(sorted(bottom["sigmas"].values(), reverse=True))
print("T sum", T.sum(), "T range", T.min(), T.max())
deep = json.loads((P / f"{TAG}_k20_deep_sigma_matched.json").read_text())
dheads = set(map(tuple, deep["heads"]))


def gini(x):
    x = np.sort(np.asarray(x, float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def match(pool, t, prefer_diverse=False):
    """pool: list[(sigma,layer,head)]; 对 t 的每个值取最近未用候选。"""
    used = set()
    sel = []
    for ti in t:
        cands = [c for c in pool if (c[1], c[2]) not in used]
        if not cands:
            break
        best = min(cands, key=lambda c: (abs(c[0] - ti), c[1], c[2]))
        if prefer_diverse:
            close = [c for c in cands if abs(c[0] - ti) <= 0.10]
            if len(close) > 1:
                cover = {}
                for l, _ in [(c[1], c[2]) for c in sel]:
                    cover[l] = cover.get(l, 0) + 1
                best = min(close, key=lambda c: (cover.get(c[1], 0), abs(c[0] - ti), c[1], c[2]))
        used.add((best[1], best[2]))
        sel.append((best[1], best[2]))
    return sel


def report(name, sel):
    sig = np.array([S[l, h] for l, h in sel])
    prof = np.sort(sig)[::-1]
    layers = sorted(set(l for l, _ in sel))
    print(f"{name}: n={len(sel)} sum={sig.sum():.3f} dev={abs(sig.sum()-T.sum())/T.sum():.2%} "
          f"maxdev={np.abs(prof-T).max():.3f} rho={spearmanr(prof, T).statistic:.4f} "
          f"gini={gini(sig):.4f} layers={layers} span={max(layers)-min(layers)}")
    return dict(sum=float(sig.sum()), maxdev=float(np.abs(prof - T).max()),
                rho=float(spearmanr(prof, T).statistic), gini=gini(sig),
                layers=layers, n_layers=len(layers))


# E4a：深层池剔除 E3b-A
pool_a = [(float(S[l, h]), l, h) for l in range(19, L) for h in range(H) if (l, h) not in dheads]
sel_a = match(pool_a, T)
ra = report("deep_concentrated", sel_a)

# E4b：全头剔除 bottom；先按基础规则，若不满足层约束改用受约束贪心
pool_b = [(float(S[l, h]), l, h) for l in range(L) for h in range(H) if (l, h) not in set(bheads)]
sel_b = match(pool_b, T)
rb = report("cross_concentrated (base rule)", sel_b)
branch = "base"
if rb["n_layers"] < 5 or (max(rb["layers"]) - min(rb["layers"])) < 12:
    sel_b = match(pool_b, T, prefer_diverse=True)
    rb = report("cross_concentrated (constrained)", sel_b)
    branch = "constrained"


def write(name, sel):
    blob = {"tag": TAG, "K": len(sel), "heads": [list(map(int, x)) for x in sel],
            "dirs": {f"{l},{h}": V[l, h].round(5).tolist() for l, h in sel},
            "sigmas": {f"{l},{h}": float(S[l, h]) for l, h in sel},
            "profile_target": T.tolist()}
    (P / f"{TAG}_k20_{name}.json").write_text(json.dumps(blob))
    print("wrote", name)


write("deep_concentrated", sel_a)
write("cross_concentrated", sel_b)
json.dump({"T": T.tolist(), "a": ra, "b": rb, "branch": branch,
           "a_heads": [list(map(int, x)) for x in sel_a],
           "b_heads": [list(map(int, x)) for x in sel_b]},
          open(OUT / "e4_selection.json", "w"))
