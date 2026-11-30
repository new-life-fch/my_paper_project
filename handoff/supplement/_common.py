"""共用：加载打分文件、配对自助。"""
import json
from pathlib import Path
import numpy as np

SC = Path("/root/autodl-tmp/my_paper_project/ch4/results/score")
PROBES = Path("/root/autodl-tmp/my_paper_project/ch4/results/probes")


def load(p):
    d = {}
    p = Path(p)
    if not p.exists():
        return d
    for line in p.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            r = json.loads(line)
            d[int(r["query_id"])] = r
    return d


def find(pattern, score=True):
    hits = sorted(SC.glob(pattern)) if score else sorted(PROBES.glob(pattern))
    return hits[-1] if hits else None


def paired(base, treat, n=5000, seed=2025, metric="f1"):
    qs = sorted(set(base) & set(treat))
    b = np.array([base[q][metric] for q in qs], dtype=float)
    t = np.array([treat[q][metric] for q in qs], dtype=float)
    d = t - b
    rng = np.random.default_rng(seed)
    m = len(qs)
    boot = np.array([d[(i := rng.integers(0, m, m))].mean() for _ in range(n)])
    pt = float(d.mean()) * 100
    return dict(diff=pt, ci_lo=float(np.percentile(boot, 2.5)) * 100,
                ci_hi=float(np.percentile(boot, 97.5)) * 100,
                p=float((boot <= 0).mean()), n=m)
