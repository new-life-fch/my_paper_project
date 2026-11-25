"""把 Qwen 靶点消融的 5 个条件 × 2 个范数整理成 results/ch4_target.json（ΔF1 + 95% CI）"""
import json, sys
from pathlib import Path
import numpy as np

CH4 = Path("/root/autodl-tmp/pw_ch4/ch4_intervention")
SC = CH4 / "results/score"
OUT = Path(__file__).resolve().parent.parent / "results/ch4_target.json"
OUT.parent.mkdir(exist_ok=True)

def load(p):
    d={}
    if not Path(p).exists(): return d
    for l in Path(p).read_text(encoding="utf-8").split("\n"):
        if l.strip():
            try: r=json.loads(l)
            except json.JSONDecodeError: continue
            d[int(r["query_id"])]=r
    return d

def boot(b,t,n=5000,seed=2025):
    rng=np.random.default_rng(seed); m=len(b); d=np.empty(n)
    for i in range(n):
        idx=rng.integers(0,m,m); d[i]=t[idx].mean()-b[idx].mean()
    return float(d.mean()), float(np.percentile(d,2.5)), float(np.percentile(d,97.5))

base=load(SC/"qwen25_7b_inst_val_rag_strict_a0.0.jsonl")
conds={
 "ch4_heads": "k20ch4",
 "random_heads": "k20rand",
 "ch3_heads": "k20ch3",
 "ch4_heads_random_dir": "k20ch4rdir",
 "random_heads_random_dir": "k20randrdir",
}
out={}
for tau in ("71.5","136.0"):
    out[tau]={}
    for name,prefix in conds.items():
        hits=sorted(SC.glob(f"qwen25_7b_inst_{prefix}_nm{tau}_val_edit_strict_a*.jsonl"))
        if not hits:
            out[tau][name]=None; continue
        d=load(hits[-1]); qs=sorted(set(base)&set(d))
        if len(qs)<300:
            out[tau][name]=None; continue
        b=np.array([base[q]["f1"] for q in qs]); t=np.array([d[q]["f1"] for q in qs])
        m,lo,hi=boot(b,t)
        out[tau][name]={"delta":100*m,"ci_lo":100*lo,"ci_hi":100*hi,"n":len(qs),"file":hits[-1].name}
        print(f"{tau:6s} {name:26s} dF1={100*m:+.2f} [{100*lo:+.2f},{100*hi:+.2f}] n={len(qs)}")
OUT.write_text(json.dumps(out,ensure_ascii=False,indent=1))
print("saved",OUT)
