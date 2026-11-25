"""build_bridge.py — 用新 ch3 逐头 AUC（_work）与 ch4 探针，生成 results/bridge_b.json"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent.parent
WORK, CH4 = HERE / "_work", Path("/root/autodl-tmp/pw_ch4/ch4_intervention")
PAIR = {"llama32_3b_inst": "llama32_3b_instruct", "llama31_8b_inst": "llama31_8b_instruct",
        "mistral_7b_inst": "mistral_7b_instruct", "qwen25_7b_inst": "qwen25_7b_instruct"}
out = {}
for c4, c3 in PAIR.items():
    r = json.loads((WORK / f"{c3}_readers.json").read_text())
    L, H = r["n_layers"], r["n_heads_per_layer"]
    A3 = np.array(r["head_val_auc"]).reshape(L, H)
    top3 = [tuple(int(x) for x in divmod(s, H)) for s in r["selected_top20"]]
    p = json.loads((CH4 / "results/probes" / f"{c4}.json").read_text())
    A4 = np.array(p["auc_matrix"])
    top4 = [tuple(x) for x in p["topk"]["32"]]
    inter = len(set(top3) & set(top4))
    exp = 20 * 32 / (L * H)
    rho = spearmanr(A3.ravel(), A4.ravel()).statistic
    d3 = float(np.mean([l / (L - 1) for l, h in top3]))
    d4 = float(np.mean([l / (L - 1) for l, h in top4]))
    out[c4] = {"L": L, "H": H, "ch3_top20": [list(map(int, x)) for x in top3],
               "ch4_topk": [list(map(int, x)) for x in top4],
               "inter": inter, "expected_by_chance": float(exp),
               "jaccard": inter / len(set(top3) | set(top4)),
               "spearman": float(rho),
               "ch3_mean_relative_depth": d3, "ch4_mean_relative_depth": d4}
    print(f"{c4:20s} L{L}H{H} inter={inter} exp={exp:.2f} rho={rho:+.3f} depth {d3:.2f}/{d4:.2f}")
(CH4 / "results/bridge_b.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print("saved")
