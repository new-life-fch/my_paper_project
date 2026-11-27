#!/usr/bin/env python
"""facts.py — 打印 00_verdict.md 需要的全部数字（新结果）"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
WORK = HERE / "_work"
RES = Path("/root/autodl-tmp/my_paper_project/ch3/results")
ORDER = ["llama32_3b", "llama31_8b", "mistral_7b", "qwen25_7b",
         "llama32_3b_instruct", "llama31_8b_instruct",
         "mistral_7b_instruct", "qwen25_7b_instruct"]


def p(*a):
    print(*a)


def main():
    R = {t: json.loads((WORK / f"{t}_readers.json").read_text())
         for t in ORDER if (WORK / f"{t}_readers.json").exists()}
    p(f"# models with data: {len(R)}")
    p("\n## A. readers (test) = judge / final / bestres(L) / attn")
    for t in ORDER:
        if t not in R:
            continue
        r = R[t]["readers"]
        p(f"{t:22s} {r['zeroshot']['test']:.4f} {r['final']['test']:.4f} "
          f"{r['bestres']['test']:.4f}(L{r['bestres']['layer']}) {r['attn']['test']:.4f}")

    S = json.loads((RES / "significance_summary_q1500.json").read_text())
    p("\n## B. edges: mean [ci] p q")
    for short in ("attn-final", "internal", "resid-judge", "train"):
        e = S["edges"][short]
        ms = e["per_model"]
        pos = sum(1 for m in ms if m["mean"] > 0)
        ci = sum(1 for m in ms if m["ci95"][0] > 0)
        sig = sum(1 for m in ms if m.get("ci_excludes_0") and m["q_bh"] < 0.05)
        rng = (min(m["mean"] for m in ms), max(m["mean"] for m in ms))
        p(f"{short:12s} pos={pos}/8 ci>0={ci}/8 q<.05={sig}/8 range=[{rng[0]:+.4f},{rng[1]:+.4f}]")
        for m in ms:
            p(f"    {m['tag']:22s} {m['mean']:+.4f} [{m['ci95'][0]:+.4f},{m['ci95'][1]:+.4f}] "
              f"p={m['p_le0']:.4f} q={m['q_bh']:.4f}")

    p("\n## C. capacity control: attn / select20 / delta / headmean / mlp_same / mlp_wide")
    for t in ORDER:
        f = RES / f"capacity_control_{t}_q1500.json"
        if not f.exists():
            continue
        c = json.loads(f.read_text())
        rd = c["readers"]
        e = c["edges"]["attn-select20chunks (KEY CONTROL)"]
        hm = c["edges"]["attn-final_headmean_ensemble"]
        p(f"{t:22s} attn={rd['attn_linear']['auc']:.4f} sel20={rd['final_select20_chunks']['auc']:.4f} "
          f"d={e['mean']:+.4f}[{e['ci95'][0]:+.4f},{e['ci95'][1]:+.4f}] p={e['p_le0']:.4f} | "
          f"headmean={rd['final_headmean_ensemble']['auc']:.4f} d={hm['mean']:+.4f}"
          f"[{hm['ci95'][0]:+.4f},{hm['ci95'][1]:+.4f}] | "
          f"mlp={rd['final_mlp_sameparams']['auc']:.4f}/{rd['final_mlp_wide']['auc']:.4f}")

    p("\n## D. prompt rewrite / fiqa")
    for m in ("llama32_3b", "qwen25_7b"):
        for t in ("terse", "verbose"):
            f = RES / f"internals_vs_output_{m}_{t}_q1500.json"
            if f.exists():
                d = json.loads(f.read_text())
                p(f"{m}_{t:8s} judge={d['llm_judge_zeroshot']:.4f} final={d['resid_final_layer(output_repr)']:.4f} "
                  f"best={d.get('resid_best_layer')} attn={d['attn_head_probe(ours)']:.4f}")
    f = RES / "internals_vs_output_llama32_3b_fiqa_bm25_q1500.json"
    if f.exists():
        d = json.loads(f.read_text())
        p(f"fiqa_bm25 judge={d['llm_judge_zeroshot']:.4f} final={d['resid_final_layer(output_repr)']:.4f} "
          f"attn={d['attn_head_probe(ours)']:.4f}")

    p("\n## E. per-model head structure")
    for t in ORDER:
        if t not in R:
            continue
        r = R[t]
        L, H = r["n_layers"], r["n_heads_per_layer"]
        A = np.array(r["head_val_auc"]).reshape(L, H)
        sel = r["selected_top20"]
        depths = [s // H / (L - 1) for s in sel]
        best = int(np.argmax(A))
        bl, bh = divmod(best, H)
        layer0 = A[0]
        p(f"{t:22s} best_head=L{bl}H{bh} {A.flat[best]:.4f} | median={np.median(A):.4f} min={A.min():.4f} "
          f"| top20 depth=[{min(depths):.2f},{max(depths):.2f}] layers={sorted(set(s//H for s in sel))} "
          f"| L0 min={layer0.min():.4f} max={layer0.max():.4f}")

    b = Path("/root/autodl-tmp/my_paper_project/ch4/results/bridge_b.json")
    if b.exists():
        B = json.loads(b.read_text())
        p("\n## F. bridge")
        for k, v in B.items():
            p(f"{k:22s} inter={v['inter']} exp={v['expected_by_chance']:.2f} rho={v['spearman']:+.3f} "
              f"depth3={v['ch3_mean_relative_depth']:.2f} depth4={v['ch4_mean_relative_depth']:.2f}")

    tgt = HERE / "results/ch4_target.json"
    if tgt.exists():
        T = json.loads(tgt.read_text())
        p("\n## G. ch4 target ablation")
        for tau, d in T.items():
            for k, v in d.items():
                if v:
                    p(f"tau={tau:6s} {k:26s} {v['delta']:+.4f} [{v['ci_lo']:+.4f},{v['ci_hi']:+.4f}] n={v['n']}")


if __name__ == "__main__":
    main()
