#!/usr/bin/env python3
"""
Premise check for "steer the model toward the evidence passage".

The head probe was selected for DECODABILITY: heads whose answer-token output
separates relevant from irrelevant passages in a SINGLE-passage prompt. The
proposed use is different in kind -- make the model attend to the right passage
inside a MULTI-passage context. This script tests the missing premise: do the
selected heads put their attention on the evidence passage at all, and does the
probe's ranking of the five candidates agree with where attention goes?

Protocol (selection on VAL, measurement on TEST)
------------------------------------------------
1. Contexts: one relevant passage + four retrieved-but-not-selected passages,
   order shuffled per context with a seeded RNG. Rebuilt from the prompt with a
   neutral reader instruction (the old "Is the document relevant?" is
   ungrammatical with five documents).
2. Attention is read at the FINAL position, i.e. the one that would generate.
3. Evidence span assigned by tokenizer offset OVERLAP (not string search). The
   unassigned-token fraction is reported as a mapping-quality check.
4. Statistic per (layer, head):
       gold_share   = attn(evidence span) / attn(all five passage spans)
       chance_share = evidence_tokens / all_passage_tokens
       normalized   = gold_share / chance_share        (>1 = prefers evidence)
   Without the length division a longer evidence passage would masquerade as
   "attended to".
5. Position-balanced: attention has a large positional component (measured: slot
   shares 0.15-0.34) and gold positions are only approximately uniform, so the
   unweighted mean is biased. We average per-gold-slot means with equal weight
   and report both.
6. Head selection happens on VAL, never test:
     - `decod` set: top-20 by validation AUC of a per-head linear probe
       (the construction the paper uses),
     - `attn`  set: top-20 by position-balanced normalized evidence attention
       measured on the VAL contexts,
   and both are evaluated on the TEST contexts, against random 20-head draws.

What this can and cannot show
-----------------------------
Attention mass is a necessary-not-sufficient proxy for influence. A NEGATIVE
result is informative (the heads are not even looking there, so steering them
toward it has no basis); a POSITIVE one only licenses the next step, not a claim
about generation quality. Labels are `is_selected` = binary relevance, not
"direct evidence for the answer", so 1-relevant/4-irrelevant is the closest
construction this data allows.

Usage:
  python scripts/evidence_attention.py --model meta-llama/Llama-3.2-3B \
      --cache results/cache/llama32_3b_q1500_instruct --tag llama32_3b
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
TOPK = 20
SEED = 42


def lr(penalty="l2"):
    return LogisticRegression(penalty=penalty, C=1.0,
                              solver="lbfgs" if penalty == "l2" else "liblinear",
                              max_iter=3000, class_weight="balanced",
                              random_state=SEED)


def load(cache, scheme, split):
    d = torch.load(os.path.join(cache, f"{scheme}_{split}.pt"), map_location="cpu")
    return (d["acts"].to(torch.float32).numpy(), d["labels"].numpy(),
            d["query_ids"].numpy())


def build_context(passages, query):
    parts, spans, pos = [], [], 0
    for i, p in enumerate(passages):
        seg = f"Document {i+1}: {p}\n"
        spans.append((pos, pos + len(seg)))
        parts.append(seg)
        pos += len(seg)
    parts.append(f"Question: {query}\nAnswer:")
    return "".join(parts), spans


def span_tokens(offsets, span):
    a, b = span
    return [i for i, (s, e) in enumerate(offsets) if s < b and e > a]


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return np.nan
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den else np.nan


def eligible_contexts(qids, labels, rows, rng, n_pos=1, n_neg=4):
    by_q = {}
    for i, (q, y) in enumerate(zip(qids, labels)):
        by_q.setdefault(int(q), []).append((i, int(y)))
    ok = [q for q, rr in by_q.items()
          if sum(y for _, y in rr) == n_pos and len(rr) == n_pos + n_neg]
    ok.sort()
    out = []
    for q in ok:
        rr = by_q[q]
        order = rng.permutation(len(rr))
        rr = [rr[i] for i in order]
        out.append({
            "query_id": q,
            "rows": [r for r, _ in rr],
            "labels": [y for _, y in rr],
            "gold_idx": int(np.argmax([y for _, y in rr])),
            "passages": [rows[r]["passage"] for r, _ in rr],
            "query": rows[rr[0][0]]["query"],
            "query_words": rows[rr[0][0]]["query"].lower().split(),
            "passage_words": [rows[r]["passage"].lower().split() for r, _ in rr],
        })
    return out


def measure(contexts, tok, model, n_layers, n_heads, args):
    gold_share_sum = np.zeros((n_layers, n_heads))
    norm_by_slot = np.zeros((n_layers, n_heads, 5))
    n_by_slot = np.zeros(5, dtype=int)
    pos_bias = np.zeros((n_layers, n_heads, 5))
    ctx_records, unassigned, n_ok = [], [], 0

    for ci, c in enumerate(contexts):
        text, spans = build_context(c["passages"], c["query"])
        enc = tok(text, return_tensors="pt", return_offsets_mapping=True,
                  truncation=True, max_length=args.max_length)
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = {k: v.to(model.device) for k, v in enc.items()}
        pspans = [span_tokens(offsets, sp) for sp in spans[:5]]
        if any(len(s) == 0 for s in pspans):
            continue
        all_pass = sorted({i for s in pspans for i in s})
        n_special = sum(1 for (a, b) in offsets if a == b)
        unassigned.append(1.0 - len(all_pass) / max(len(offsets) - n_special, 1))

        with torch.no_grad():
            out = model(**enc, output_attentions=True)
        gold = np.array(pspans[c["gold_idx"]])
        chance = len(gold) / sum(len(s) for s in pspans)

        mass = np.zeros((n_layers, n_heads, 5))
        for li in range(n_layers):
            A = out.attentions[li][0, :, -1, :].float().cpu().numpy()   # [H, S]
            sub = A[:, all_pass]
            pm = sub.sum(axis=1)
            gm = A[:, gold].sum(axis=1)
            share = np.divide(gm, pm, out=np.zeros_like(gm), where=pm > 0)
            gold_share_sum[li] += share
            if chance > 0:
                norm_by_slot[li, :, c["gold_idx"]] += share / chance
            for k, s in enumerate(pspans):
                mass[li, :, k] = sub[:, np.isin(all_pass, s)].sum(axis=1)
            pos_bias[li] += mass[li]
        n_by_slot[c["gold_idx"]] += 1
        ctx_records.append({"gold_pos": c["gold_idx"], "probe_scores": c["probe_scores"],
                            "mass": mass, "query_words": c["query_words"],
                            "passage_words": c["passage_words"]})
        n_ok += 1
        del out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if (ci + 1) % 50 == 0:
            print(f"    {ci+1}/{len(contexts)}", flush=True)

    # Position-balanced mean: average the per-gold-slot MEANS (each slot divided
    # by ITS OWN count), then average over occupied slots. Dividing the sum over
    # slots by the number of slots instead would just reproduce the per-slot
    # count (~38 here) rather than a normalised attention ratio.
    occ = n_by_slot > 0
    per_slot_mean = np.divide(
        norm_by_slot, n_by_slot.reshape(1, 1, -1),
        out=np.zeros_like(norm_by_slot), where=n_by_slot.reshape(1, 1, -1) > 0)
    balanced = per_slot_mean[:, :, occ].mean(axis=2)
    return {
        "n_contexts": n_ok,
        "unassigned": float(np.mean(unassigned)) if unassigned else float("nan"),
        "gold_share": gold_share_sum / max(n_ok, 1),
        "norm_by_slot": norm_by_slot,
        "n_by_slot": n_by_slot,
        "norm_balanced": balanced,
        "norm_unweighted": norm_by_slot.sum(axis=2) / max(n_ok, 1),
        "pos_bias": pos_bias / max(n_ok, 1),
        "ctx": ctx_records,
    }


def identify(ctx_recs, flat_set, n_heads):
    """Can this head set PICK the evidence among the five candidates?

    `mean_normalized` measures sensitivity (does the set allocate extra attention
    to the evidence when present). Identification is a different question: rank
    the five passages by this set's attention mass and look at where the evidence
    lands. This is what "can they identify the gold passage" means operationally.
    """
    L = np.array([i // n_heads for i in flat_set])
    H = np.array([i % n_heads for i in flat_set])
    agg = np.stack([rec["mass"][L, H, :].sum(axis=0) for rec in ctx_recs])  # [n,5]
    ranks = np.array([int(np.where(np.argsort(agg[i])[::-1]
                                   == rec["gold_pos"])[0][0]) + 1
                      for i, rec in enumerate(ctx_recs)])
    # per-context AUC: evidence vs the four others (ties count 0.5)
    aucs = []
    for i, rec in enumerate(ctx_recs):
        g = agg[i][rec["gold_pos"]]
        others = np.delete(agg[i], rec["gold_pos"])
        aucs.append(float((g > others).mean() + 0.5 * (g == others).mean()))
    ranks = ranks.astype(int)
    n = len(ranks)
    return {
        "mean_gold_rank": round(float(ranks.mean()), 4),
        "chance_rank": 3.0,
        "top1_accuracy": round(float((ranks == 1).mean()), 4),
        "top2_accuracy": round(float((ranks <= 2).mean()), 4),
        "gold_rank_histogram": np.bincount(ranks, minlength=6).tolist()[1:],
        "mean_auc_evidence_vs_others": round(float(np.mean(aucs)), 4),
        "n_contexts": int(n),
    }


def lexical_rank(ctx_recs):
    """Gold rank by query-passage lexical overlap.

    Confound check: if the evidence passage also wins on plain word overlap, then
    attention "finding" it may just be lexical matching, not relevance.
    """
    ranks = []
    for rec in ctx_recs:
        q = set(rec["query_words"])
        sc = [len(q & set(pw)) / max(len(q), 1) for pw in rec["passage_words"]]
        ranks.append(int(np.where(np.argsort(sc)[::-1] == rec["gold_pos"])[0][0]) + 1)
    ranks = np.array(ranks)
    return {"mean_gold_rank_by_overlap": round(float(ranks.mean()), 4),
            "chance_rank": 3.0,
            "top1_accuracy_by_overlap": round(float((ranks == 1).mean()), 4),
            "gold_rank_histogram_by_overlap": np.bincount(ranks, minlength=6).tolist()[1:]}


def within_context(ctx_recs, flat_set, n_heads, n_boot, seed):
    L = np.array([i // n_heads for i in flat_set])
    H = np.array([i % n_heads for i in flat_set])
    agg = np.stack([rec["mass"][L, H, :].sum(axis=0) for rec in ctx_recs])
    ranks = np.array([int(np.where(np.argsort(rec["probe_scores"])[::-1]
                                   == rec["gold_pos"])[0][0]) + 1
                      for rec in ctx_recs])
    rhos = np.array([spearman(rec["probe_scores"], agg[i])
                     for i, rec in enumerate(ctx_recs)])
    rhos = rhos[np.isfinite(rhos)]
    rng = np.random.default_rng(seed)
    boot = np.array([rhos[rng.integers(0, len(rhos), len(rhos))].mean()
                     for _ in range(n_boot)])
    return {
        "mean_gold_rank_by_probe": round(float(ranks.mean()), 4),
        "gold_rank_histogram": np.bincount(ranks, minlength=6).tolist()[1:],
        "chance_rank": 3.0,
        "spearman_mean": round(float(rhos.mean()), 4),
        "spearman_ci95": [round(float(np.percentile(boot, 2.5)), 4),
                          round(float(np.percentile(boot, 97.5)), 4)],
        "frac_contexts_positive": round(float((rhos > 0).mean()), 4),
        "n_contexts": int(len(rhos)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    sys.path.insert(0, ROOT)
    from src.cache_paths import resolve_cache
    from src.data import load_ms_marco, split_by_query
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cache = resolve_cache(args.cache)
    meta = json.load(open(os.path.join(cache, "meta.json")))

    Atr, ytr, _ = load(cache, "attn", "train")
    Ava, yva, qva = load(cache, "attn", "val")
    Ate, yte, qte = load(cache, "attn", "test")

    from joblib import Parallel, delayed
    n_jobs = max(1, min(16, os.cpu_count() or 4))

    def hauc(h):
        m = lr(penalty="l1").fit(Atr[:, h, :], ytr)
        return roc_auc_score(yva, m.predict_proba(Ava[:, h, :])[:, 1])
    vaucs = np.array(Parallel(n_jobs=n_jobs)(
        delayed(hauc)(h) for h in range(Atr.shape[1])))
    sel_decod = np.argsort(vaucs)[::-1][:TOPK]
    feats = lambda X: np.concatenate([X[:, h, :] for h in sel_decod], axis=1)
    probe = lr().fit(feats(Atr), ytr)
    proto_auc = float(roc_auc_score(yte, probe.predict_proba(feats(Ate))[:, 1]))
    proj_va = probe.decision_function(feats(Ava)).astype(np.float64)
    proj_te = probe.decision_function(feats(Ate)).astype(np.float64)
    print(f"[{args.tag}] decodability probe reproduced: test AUC {proto_auc:.4f}")

    samples = load_ms_marco(n_queries=int(meta.get("n_queries", 1500)),
                            max_passages_per_query=5, seed=int(meta.get("seed", 42)))
    tr_s, va_s, te_s = split_by_query(samples, seed=int(meta.get("seed", 42)))
    if len(va_s) != len(yva) or len(te_s) != len(yte):
        raise SystemExit("row mismatch between rebuild and cache")

    rng = np.random.default_rng(args.seed)
    ctx_val = eligible_contexts(qva, yva, va_s, rng)
    ctx_test = eligible_contexts(qte, yte, te_s, rng)
    for c in ctx_val:
        c["probe_scores"] = [float(proj_va[r]) for r in c["rows"]]
    for c in ctx_test:
        c["probe_scores"] = [float(proj_te[r]) for r in c["rows"]]
    print(f"[{args.tag}] contexts: val {len(ctx_val)}, test {len(ctx_test)}")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    _dt = torch.float16 if args.dtype == "float16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map="auto", dtype=_dt, attn_implementation="eager")
    model.eval()
    n_layers, n_heads = model.config.num_hidden_layers, model.config.num_attention_heads
    print(f"[{args.tag}] {n_layers}L x {n_heads}H; attention at the final position")

    print("  measuring VAL contexts (head selection set)...")
    val = measure(ctx_val, tok, model, n_layers, n_heads, args)
    print("  measuring TEST contexts...")
    tst = measure(ctx_test, tok, model, n_layers, n_heads, args)

    sel_attn = np.argsort(val["norm_balanced"].ravel())[::-1][:TOPK]

    def stats(flat):
        L = np.array([i // n_heads for i in flat])
        H = np.array([i % n_heads for i in flat])
        return {"mean_norm_balanced_test": round(float(tst["norm_balanced"][L, H].mean()), 4),
                "mean_norm_unweighted_test": round(float(tst["norm_unweighted"][L, H].mean()), 4),
                "mean_gold_share_test": round(float(tst["gold_share"][L, H].mean()), 4),
                "layers": L.tolist(), "heads": H.tolist()}

    all_flat = np.arange(n_layers * n_heads)
    rng2 = np.random.default_rng(args.seed)
    draws = np.array([tst["norm_balanced"].ravel()[
        rng2.choice(all_flat, TOPK, replace=False)].mean() for _ in range(args.n_boot)])
    dec, att = stats(sel_decod), stats(sel_attn)
    for rec in (dec, att):
        rec["percentile_vs_random_draws"] = round(
            float((draws < rec["mean_norm_balanced_test"]).mean()), 4)

    wd = within_context(tst["ctx"], sel_decod, n_heads, 1000, args.seed)
    wa = within_context(tst["ctx"], sel_attn, n_heads, 1000, args.seed)

    pb = tst["pos_bias"].mean(axis=1)
    pbs = np.divide(pb, pb.sum(axis=1, keepdims=True),
                    out=np.zeros_like(pb), where=pb.sum(axis=1, keepdims=True) > 0)

    rep = {
        "tag": args.tag, "model": args.model,
        "n_contexts_val": val["n_contexts"], "n_contexts_test": tst["n_contexts"],
        "n_layers": n_layers, "n_heads": n_heads,
        "decodability_probe_test_auc": round(proto_auc, 4),
        "protocol": "1 relevant + 4 retrieved-not-selected passages per context, "
                    "order shuffled; attention at the final position; spans from "
                    "tokenizer offsets; normalized = gold_share / gold_token_share "
                    "(>1 = prefers evidence); head selection on VAL, measurement on "
                    "TEST; position-balanced averaging over gold slots.",
        "span_mapping": {"unassigned_fraction_val": round(float(val["unassigned"]), 4),
                         "unassigned_fraction_test": round(float(tst["unassigned"]), 4)},
        "gold_slot_histogram_test": tst["n_by_slot"].tolist(),
        "position_bias_share_by_slot_test": [round(float(x), 4) for x in pbs.mean(axis=0)],
        "decodability20": dec,
        "attention20": att,
        "random20_draws": {"mean": round(float(draws.mean()), 4),
                           "p95": round(float(np.percentile(draws, 95)), 4)},
        "overlap_attention_val20_vs_decodability20": int(
            len(set(sel_attn.tolist()) & set(sel_decod.tolist()))),
        "all_heads_test": {
            "mean_norm_balanced": round(float(tst["norm_balanced"].mean()), 4),
            "max_norm_balanced": round(float(tst["norm_balanced"].max()), 4),
            "argmax_layer": int(np.unravel_index(tst["norm_balanced"].argmax(),
                                                 tst["norm_balanced"].shape)[0]),
            "argmax_head": int(np.unravel_index(tst["norm_balanced"].argmax(),
                                                tst["norm_balanced"].shape)[1]),
        },
        "within_context": {"decodability20": wd, "attention20": wa},
        "identification": {
            "decodability20": identify(tst["ctx"], sel_decod, n_heads),
            "attention20": identify(tst["ctx"], sel_attn, n_heads),
            "all_heads": identify(tst["ctx"], all_flat, n_heads),
            "lexical_overlap_control": lexical_rank(tst["ctx"]),
        },
        "per_head_norm_balanced_test": [
            [round(float(tst["norm_balanced"][l, h]), 4) for h in range(n_heads)]
            for l in range(n_layers)],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    p = args.out or f"rag_scenario/results/evidence_attention_{args.tag}.json"
    json.dump(rep, open(os.path.join(ROOT, p), "w"), indent=2)

    print(f"\n  span mapping (test): unassigned "
          f"{rep['span_mapping']['unassigned_fraction_test']}")
    print(f"  gold slot histogram (test): {rep['gold_slot_histogram_test']}")
    print(f"  position bias by slot: {rep['position_bias_share_by_slot_test']}")
    print(f"  all heads: mean {rep['all_heads_test']['mean_norm_balanced']:.4f}, "
          f"max {rep['all_heads_test']['max_norm_balanced']:.4f} at "
          f"L{rep['all_heads_test']['argmax_layer']}h{rep['all_heads_test']['argmax_head']}")
    print(f"  decodability-20 : norm {dec['mean_norm_balanced_test']:.4f} "
          f"({dec['percentile_vs_random_draws']:.3f} pct vs random 20)")
    print(f"  attention-20    : norm {att['mean_norm_balanced_test']:.4f} "
          f"({att['percentile_vs_random_draws']:.3f} pct vs random 20)")
    print(f"  overlap(attn-val20, decod-20) = "
          f"{rep['overlap_attention_val20_vs_decodability20']}/20")
    print(f"  within-context: gold rank by probe mean {wd['mean_gold_rank_by_probe']:.3f} "
          f"(chance 3.0), hist {wd['gold_rank_histogram']}")
    print(f"  Spearman decod-20 {wd['spearman_mean']:+.4f} CI {wd['spearman_ci95']} | "
          f"attn-20 {wa['spearman_mean']:+.4f} CI {wa['spearman_ci95']}")
    idn = rep["identification"]
    for k in ("decodability20", "attention20", "all_heads"):
        v = idn[k]
        print(f"  IDENTIFY {k:14s} gold rank {v['mean_gold_rank']:.3f} (chance 3.0), "
              f"top1 {v['top1_accuracy']:.3f}, top2 {v['top2_accuracy']:.3f}, "
              f"AUC {v['mean_auc_evidence_vs_others']:.3f}")
    lv = idn["lexical_overlap_control"]
    print(f"  lexical-overlap baseline: gold rank {lv['mean_gold_rank_by_overlap']:.3f}, "
          f"top1 {lv['top1_accuracy_by_overlap']:.3f}")
    print(f"\nwrote {p}  ({rep['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
