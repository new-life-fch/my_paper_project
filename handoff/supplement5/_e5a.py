"""E5a：逐头方向质量（查询级自助 cos、Cohen's d、Sarle 双峰系数）。"""
import json
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path("/root/autodl-tmp/my_paper_project")
D = ROOT / "ch4/data"
P = ROOT / "ch4/results/probes"
CACHE = ROOT / "handoff/supplement5/_cache"
TAB = ROOT / "handoff/supplement5/tables"
TAG = "qwen25_7b_inst"
B = 200
SEED = 2025

lab = {}
for line in (D / "labels_train.jsonl").read_text(encoding="utf-8").split("\n"):
    if line.strip():
        r = json.loads(line)
        lab[int(r["query_id"])] = r["y"]
z = np.load(D / "acts" / TAG / "train.npz")
qids = z["query_ids"].astype(np.int64)
id2row = {int(q): i for i, q in enumerate(qids)}
rows = [id2row[q] for q in lab if q in id2row]
qlist = [q for q in lab if q in id2row]
X = z["head"][rows].astype(np.float32)
y = np.array([lab[q] for q in qlist])
Q = np.array(qlist)
uq = np.unique(Q)
print("rows", len(rows), "queries", len(uq))

# 每查询的 sum / count（用于查询级自助）
qidx = {q: np.where(Q == q)[0] for q in uq}
rng = np.random.default_rng(SEED)
boots = [rng.choice(len(uq), len(uq), replace=True) for _ in range(B)]


def quality(l, h):
    x = X[:, l, h, :]
    pos, neg = x[y == 1], x[y == 0]
    v = pos.mean(0) - neg.mean(0)
    v /= (np.linalg.norm(v) + 1e-8)
    proj = x @ v
    d = (proj[y == 1].mean() - proj[y == 0].mean()) / (
        np.sqrt(((proj[y == 1].var(ddof=1) * (y == 1).sum() + proj[y == 0].var(ddof=1) * (y == 0).sum())
                / ((y == 1).sum() + (y == 0).sum() - 2))) + 1e-12)
    g1 = stats.skew(proj); g2 = stats.kurtosis(proj)   # excess
    bc = (g1 ** 2 + 1) / (g2 + 3 + 1e-12)
    # 查询级自助
    sums_pos = np.zeros((len(uq), proj.shape[0]))
    qsum_pos, qsum_neg = {}, {}
    for i, q in enumerate(uq):
        ii = qidx[q]
        qsum_pos[i] = x[ii][y[ii] == 1].sum(0) if (y[ii] == 1).any() else np.zeros(x.shape[1])
        qsum_neg[i] = x[ii][y[ii] == 0].sum(0) if (y[ii] == 0).any() else np.zeros(x.shape[1])
    qc_pos = np.array([int((y[qidx[q]] == 1).sum()) for q in uq])
    qc_neg = np.array([int((y[qidx[q]] == 0).sum()) for q in uq])
    SP = np.stack([qsum_pos[i] for i in range(len(uq))])
    SN = np.stack([qsum_neg[i] for i in range(len(uq))])
    cs = []
    for b in boots:
        cp, cn = qc_pos[b].sum(), qc_neg[b].sum()
        if cp == 0 or cn == 0:
            continue
        vb = SP[b].sum(0) / cp - SN[b].sum(0) / cn
        vb /= (np.linalg.norm(vb) + 1e-8)
        cs.append(float(vb @ v))
    cs = np.array(cs)
    return dict(cos_mean=float(cs.mean()), cos_min=float(cs.min()), cos_sd=float(cs.std(ddof=1)),
                cohen_d=float(d), bimodality=float(bc))


CONDS = [("bottom_heads", "k20_bottom", "k20bottom"),
         ("cross_concentrated", "k20_cross_concentrated", "k20cross_concentrated"),
         ("deep_sigma_matched", "k20_deep_sigma_matched", "k20deep_sigma_matched"),
         ("deep_concentrated", "k20_deep_concentrated", "k20deep_concentrated"),
         ("ch4_heads", "k20_ch4", "k20ch4"),
         ("ch3_heads", "k20_ch3", "k20ch3"),
         ("random_heads", "k20_rand", "k20rand"),
         ("sigma_max_among_high_auc", "k20_sigmamax", "k20sigmamax"),
         ("rank21_40", "k20_rank21_40", "k20rank21_40")]

rows_out, summ = [], []
cache_q = {}
for name, probe, spref in CONDS:
    blob = json.loads((P / f"{TAG}_{probe}.json").read_text())
    heads = [tuple(h) for h in blob["heads"]]
    sig = np.array([blob["sigmas"][f"{l},{h}"] for l, h in heads])
    f71 = sorted(Path(ROOT / f"ch4/results/score").glob(f"{TAG}_{spref}_nm71.5_val_edit_strict_a*.jsonl"))[-1]
    alpha = float(f71.stem.split("_a")[-1])
    qs = []
    for l, h in heads:
        key = (l, h)
        if key not in cache_q:
            cache_q[key] = quality(l, h)
        q = cache_q[key]
        qs.append(q)
        rows_out.append([TAG, name, l, h, f"{sig[heads.index((l, h))]:.4f}", f"{alpha:.4f}",
                         f"{alpha*sig[heads.index((l, h))]:.4f}",
                         f"{q['cos_mean']:.4f}", f"{q['cos_min']:.4f}", f"{q['cos_sd']:.4f}",
                         f"{q['cohen_d']:.4f}", f"{q['bimodality']:.4f}", "alpha=71.5 档"])
    from pathlib import Path as _P
    d71 = _P(ROOT/"handoff/supplement/_common.py")
    import sys as _sys
    _sys.path.insert(0, str(ROOT/"handoff/supplement"))
    from _common import load as _load, SC as _SC
    _base = _load(_SC/f"{TAG}_val_rag_strict_a0.0.jsonl")
    def _df1(tau):
        f = sorted(_SC.glob(f"{TAG}_{spref}_nm{tau}_val_edit_strict_a*.jsonl"))[-1]
        d = _load(f); qq = sorted(set(_base) & set(d))
        return 100*sum(d[q]["f1"]-_base[q]["f1"] for q in qq)/len(qq)
    summ.append([name, len(heads), f"{np.mean([q['cos_mean'] for q in qs]):.4f}",
                 f"{np.mean([q['cos_min'] for q in qs]):.4f}",
                 f"{np.mean([q['cohen_d'] for q in qs]):.4f}",
                 f"{np.min([q['cohen_d'] for q in qs]):.4f}",
                 f"{sig.mean():.4f}", f"{sig.sum():.4f}", f"{_df1('71.5'):.4f}", f"{_df1('136.0'):.4f}",
                 "alpha 按 71.5 档"])
    print(name, "cos", round(float(np.mean([q['cos_mean'] for q in qs])), 4),
          "d'", round(float(np.mean([q['cohen_d'] for q in qs])), 4))

with (TAB / "t_dir_quality.tsv").open("w", encoding="utf-8") as f:
    f.write("model_key\tcondition\tlayer\thead\tsigma\talpha\tshift_alpha_sigma\tcos_mean\tcos_min\t"
            "cos_sd\tcohen_d\tbimodality\tnote\n")
    for r in rows_out:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# E5a: cos=查询级自助 B=200 重算 com 方向与全量方向的余弦；"
            "cohen_d=投影的 Cohen's d；bimodality=Sarle 系数(>0.555 提示双峰)；alpha 为 71.5 档\n")
with (TAB / "t_dir_quality_summary.tsv").open("w", encoding="utf-8") as f:
    f.write("condition\tn_heads\tcos_mean\tcos_min_mean\tcohen_d_mean\tcohen_d_min\tsigma_mean\t"
            "sum_sigma\tdelta_f1_71p5\tdelta_f1_136\tnote\n")
    for r in summ:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# E5a 汇总；ΔF1 列留待 _e5_tables.py 填入\n")
print("saved")
