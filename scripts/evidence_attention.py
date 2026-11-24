#!/usr/bin/env python3
"""
Premise check for the "steer the model toward the evidence passage" idea.

The head probe was selected for DECODABILITY: heads whose answer-token output
linearly separates relevant from irrelevant passages in a SINGLE-passage prompt.
The proposed use is different in kind -- make the model attend to the right
passage inside a MULTI-passage context. Nothing so far establishes the premise,
namely that the selected heads put their attention on the evidence passage at
all. This script measures exactly that.

Design
------
For each query we take the one relevant passage (MS MARCO `is_selected`) and the
four retrieved-but-not-selected passages, shuffle their order with a seeded RNG
(so the evidence position is not fixed), and build a reader prompt:

    Document 1: ... Document 5: ... Question: ... Answer:

Attention is read from the final position (the one that would generate the
answer) and, for each (layer, head), we compute

    gold_mass     = attention to the evidence passage's token span
    passage_mass  = attention to all five passages' spans (excludes scaffold)
    gold_share    = gold_mass / passage_mass
    chance_share  = gold_tokens / all_passage_tokens
    normalized    = gold_share / chance_share      (>1 means "prefers evidence")

`normalized` is the statistic that matters: without dividing by the length
share, a merely longer evidence passage would masquerade as "attended to".

Why the span mapping uses offsets
---------------------------------
We tokenise the fully assembled string once with `return_offsets_mapping=True`
and assign each token to the passage whose character span it OVERLAPS. Tokenising
the segments separately and concatenating ids would differ from the model's own
tokenisation at the boundaries (BPE merges trailing text with the separator), and
a character search would silently mismatch on repeated text.

What this can and cannot show
-----------------------------
Attention mass is a necessary-not-sufficient proxy for influence: a head can
attend to a span whose value vectors the residual does not use. So a NEGATIVE
result is informative (the heads are not even looking there, so steering them
toward it has no basis) while a POSITIVE result only licenses the next step, not
a claim about generation quality.

Labels: `is_selected` is binary relevance, not "direct evidence for the answer".
The 1-relevant/4-irrelevant construction is the closest this data allows; it
tests "does attention find the relevant passage among irrelevant ones", which is
a prerequisite, not the full RAG claim.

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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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


def build_context(passages, query, tok):
    """Assemble the reader prompt and return it plus each passage's char span."""
    parts, spans, pos = [], [], 0
    for i, p in enumerate(passages):
        seg = f"Document {i+1}: {p}\n"
        spans.append((pos, pos + len(seg)))
        parts.append(seg)
        pos += len(seg)
    seg = f"Question: {query}\nAnswer:"
    spans.append(None)                     # the scaffold, not a passage
    parts.append(seg)
    return "".join(parts), spans


def span_token_index(offsets, span):
    """Token indices whose character span OVERLAPS `span`."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-contexts", type=int, default=0, help="0 = all eligible")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    sys.path.insert(0, ROOT)
    from src.cache_paths import resolve_cache
    from src.data import load_ms_marco, split_by_query
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cache = resolve_cache(args.cache)
    meta = json.load(open(os.path.join(cache, "meta.json")))
    n_heads_cfg = int(meta["n_heads"])

    # ---------------- probe: identical construction to significance.py --------
    Atr, ytr, _ = load(cache, "attn", "train")
    Ava, yva, _ = load(cache, "attn", "val")
    Ate, yte, qte = load(cache, "attn", "test")
    from joblib import Parallel, delayed
    n_jobs = max(1, min(16, os.cpu_count() or 4))

    def hauc(h):
        m = lr(penalty="l1").fit(Atr[:, h, :], ytr)
        return roc_auc_score(yva, m.predict_proba(Ava[:, h, :])[:, 1])
    vaucs = np.array(Parallel(n_jobs=n_jobs)(
        delayed(hauc)(h) for h in range(Atr.shape[1])))
    sel = np.argsort(vaucs)[::-1][:TOPK]
    feats = lambda X: np.concatenate([X[:, h, :] for h in sel], axis=1)
    probe = lr().fit(feats(Atr), ytr)
    proto_auc = float(roc_auc_score(yte, probe.predict_proba(feats(Ate))[:, 1]))
    print(f"[{args.tag}] probe reproduced: head-probe test AUC = {proto_auc:.4f}")

    # ---------------- eligible contexts: exactly 1 positive + 4 negatives -----
    by_q = {}
    for i, (q, y) in enumerate(zip(qte, yte)):
        by_q.setdefault(int(q), []).append((i, int(y)))
    eligible = [q for q, rows in by_q.items()
                if sum(y for _, y in rows) == 1 and len(rows) == 5]
    eligible.sort()
    if args.n_contexts:
        eligible = eligible[:args.n_contexts]
    print(f"[{args.tag}] {len(eligible)} contexts with exactly 1 relevant + 4 negatives")

    samples = load_ms_marco(n_queries=int(meta.get("n_queries", 1500)),
                            max_passages_per_query=5, seed=int(meta.get("seed", 42)))
    _, _, test_s = split_by_query(samples, seed=int(meta.get("seed", 42)))
    if len(test_s) != len(yte):
        raise SystemExit(f"row mismatch {len(test_s)} vs {len(yte)}")
    for x, yy in zip(test_s, yte):
        if int(x["label"]) != int(yy):
            raise SystemExit("label mismatch between rebuild and cache")

    rng = np.random.default_rng(args.seed)
    contexts = []
    for q in eligible:
        rows = by_q[q]
        order = rng.permutation(len(rows))          # shuffle: evidence position varies
        rows = [rows[i] for i in order]
        ctx = {"query_id": q,
               "rows": [r for r, _ in rows],
               "labels": [y for _, y in rows],
               "passages": [test_s[r]["passage"] for r, _ in rows],
               "query": test_s[rows[0][0]]["query"]}
        contexts.append(ctx)
    gold_pos = [int(np.argmax(c["labels"])) for c in contexts]
    print(f"[{args.tag}] gold position histogram "
          f"{np.bincount(gold_pos, minlength=5).tolist()} (target: uniform ~{len(contexts)//5})")

    # probe score for each of the 5 passages, from the CACHED single-passage pass
    proj = probe.decision_function(feats(Ate)).astype(np.float64)
    for c in contexts:
        c["probe_scores"] = [float(proj[r]) for r in c["rows"]]
        c["gold_idx"] = int(np.argmax(c["labels"]))

    # ---------------- model + attention --------------------------------------
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    _dt = torch.float16 if args.dtype == "float16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map="auto", dtype=_dt, attn_implementation="eager")
    model.eval()
    n_layers = model.config.num_hidden_layers
    n_heads = model.config.num_attention_heads
    print(f"[{args.tag}] {n_layers}L x {n_heads}H; reading attention at the final position")

    # per-head accumulators over contexts
    gold_share_sum = np.zeros((n_layers, n_heads))
    norm_sum = np.zeros((n_layers, n_heads))
    pos_bias = np.zeros((n_layers, n_heads, 5))
    n_ok = 0
    unassigned_frac = []
    ctx_records = []

    for ci, c in enumerate(contexts):
        text, spans = build_context(c["passages"], c["query"], tok)
        enc = tok(text, return_tensors="pt", return_offsets_mapping=True,
                  truncation=True, max_length=args.max_length)
        assert "offset_mapping" in enc, "tokenizer must be fast (need offsets)"
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = {k: v.to(model.device) for k, v in enc.items()}

        pspans = [span_token_index(offsets, sp) for sp in spans[:5]]
        if any(len(s) == 0 for s in pspans):
            continue
        all_pass = sorted({i for s in pspans for i in s})
        covered = len(all_pass)
        total_special = sum(1 for (a, b) in offsets if a == b)   # special tokens
        unassigned_frac.append(1.0 - covered / max(len(offsets) - total_special, 1))

        with torch.no_grad():
            out = model(**enc, output_attentions=True)
        # attn: tuple of L tensors [1, H, S, S]; row = last query position
        S = enc["input_ids"].shape[1]
        gold = np.array(pspans[c["gold_idx"]])
        glen = len(gold)
        plen = sum(len(s) for s in pspans)
        chance = glen / plen

        per_passage_mass = np.zeros((n_layers, n_heads, 5))
        for li in range(n_layers):
            A = out.attentions[li][0, :, -1, :].float().cpu().numpy()   # [H, S]
            # restrict to passage columns, renorm by passage mass
            sub = A[:, all_pass]
            pm = sub.sum(axis=1)                                     # [H]
            gm = A[:, gold].sum(axis=1)                              # [H]
            share = np.divide(gm, pm, out=np.zeros_like(gm), where=pm > 0)
            gold_share_sum[li] += share
            norm_sum[li] += share / chance if chance > 0 else 0.0
            for k, s in enumerate(pspans):
                per_passage_mass[li, :, k] = sub[:, np.isin(all_pass, s)].sum(axis=1)
            pos_bias[li] += per_passage_mass[li]
        ctx_records.append({"gold_pos": c["gold_idx"], "glen": glen, "plen": plen,
                            "chance": chance,
                            "probe_scores": c["probe_scores"],
                            "mass": per_passage_mass})
        n_ok += 1
        del out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if (ci + 1) % 20 == 0:
            print(f"    {ci+1}/{len(contexts)} contexts", flush=True)

    if n_ok == 0:
        raise SystemExit("no context produced usable spans")

    gold_share = gold_share_sum / n_ok
    normalized = norm_sum / n_ok
    pos_bias = pos_bias / n_ok

    # ---------------- the twenty decodability-selected heads -----------------
    sel_layers = (sel // n_heads).tolist()
    sel_heads = (sel % n_heads).tolist()
    sel_norm = np.array([normalized[l, h] for l, h in zip(sel_layers, sel_heads)])
    all_heads = [(l, h) for l in range(n_layers) for h in range(n_heads)]

    rng2 = np.random.default_rng(args.seed)
    draws = np.array([
        np.mean([normalized[all_heads[i][0], all_heads[i][1]]
                 for i in rng2.choice(len(all_heads), TOPK, replace=False)])
        for _ in range(2000)])
    pct = float((draws < sel_norm.mean()).mean())

    # heads ranked by attention-to-evidence, vs the decodability ranking
    rank_attn = np.argsort([normalized[l, h] for l, h in all_heads])[::-1]
    rank_dec = list(sel)
    top20_attn = set(rank_attn[:TOPK].tolist())
    overlap = len(top20_attn & set(rank_dec))
    head_idx_of = {i: k for k, i in enumerate([l * n_heads + h for l, h in all_heads])}
    dec_positions = [head_idx_of[i] for i in rank_dec]

    # position bias: mean share by slot (1..5), regardless of which is gold.
    # pos_bias is already [L, H, 5]; normalise over the slot axis so each head's
    # slot shares sum to 1 (summing over the head axis here would be a bug).
    slot_share = pos_bias
    tot = slot_share.sum(axis=2, keepdims=True)
    slot_share = np.divide(slot_share, tot, out=np.zeros_like(slot_share),
                           where=tot > 0)
    mean_slot = slot_share.mean(axis=(0, 1))

    # ---------------- within-context rank agreement --------------------------
    # Per context: does the probe's ordering of the five passages agree with the
    # ordering implied by attention mass? This is a WITHIN-context statistic, so
    # position, passage length and query difficulty are all held fixed by
    # construction -- it is the set-level comparison the design needs.
    agg = np.stack([sum(rec["mass"][l][h] for l, h in zip(sel_layers, sel_heads))
                    for rec in ctx_records])          # [n, 5]
    rhos = [spearman(rec["probe_scores"], agg[i])
            for i, rec in enumerate(ctx_records)]
    rhos = np.array([r for r in rhos if np.isfinite(r)])
    gold_rank_by_probe = []
    for rec in ctx_records:
        order = np.argsort(rec["probe_scores"])[::-1]
        gold_rank_by_probe.append(int(np.where(order == rec["gold_pos"])[0][0]) + 1)

    rep = {
        "tag": args.tag, "model": args.model,
        "n_contexts": n_ok,
        "n_layers": n_layers, "n_heads": n_heads,
        "probe_test_auc": round(proto_auc, 4),
        "protocol": "1 relevant + 4 retrieved-not-selected passages, order "
                    "shuffled per context; attention read at the final token; "
                    "per-passage spans from tokenizer offsets; normalized = "
                    "gold_share / gold_token_share (>1 = prefers evidence). "
                    "Probe scores come from the cached SINGLE-passage forward "
                    "pass, so they are per-passage and independent of this run.",
        "span_mapping": {
            "mean_unassigned_token_fraction": round(float(np.mean(unassigned_frac)), 4),
            "n_contexts_used": n_ok},
        "gold_position_histogram": np.bincount(gold_pos, minlength=5).tolist(),
        "lengths": {"mean_gold_tokens": round(float(np.mean([r["glen"] for r in ctx_records])), 1),
                    "mean_all_passage_tokens": round(float(np.mean([r["plen"] for r in ctx_records])), 1)},
        "selected_20_heads": {
            "mean_gold_share": round(float(gold_share_sum.mean() / n_ok), 4),
            "mean_normalized": round(float(sel_norm.mean()), 4),
            "median_normalized": round(float(np.median(sel_norm)), 4),
            "frac_normalized_gt_1": round(float((sel_norm > 1).mean()), 4),
            "random_20_head_draws": {"mean": round(float(draws.mean()), 4),
                                     "p95": round(float(np.percentile(draws, 95)), 4)},
            "percentile_vs_random_draws": round(pct, 4),
            "layers": sel_layers, "heads": sel_heads,
        },
        "all_heads_summary": {
            "mean_normalized": round(float(normalized.mean()), 4),
            "max_normalized": round(float(normalized.max()), 4),
            "argmax_layer": int(np.unravel_index(normalized.argmax(), normalized.shape)[0]),
            "argmax_head": int(np.unravel_index(normalized.argmax(), normalized.shape)[1]),
        },
        "overlap_top20_attention_vs_top20_decodability": {
            "n_overlap": int(overlap),
            "jaccard": round(overlap / (2 * TOPK - overlap), 4),
            "decodability_rank_positions": dec_positions,
        },
        "position_bias_mean_share_by_slot": [round(float(x), 4) for x in mean_slot],
        "within_context_agreement": {
            "spearman_probe_vs_attention_mean": round(float(rhos.mean()), 4),
            "spearman_ci95": [round(float(np.percentile(rhos, 2.5)), 4),
                              round(float(np.percentile(rhos, 97.5)), 4)],
            "frac_contexts_positive": round(float((rhos > 0).mean()), 4),
            "gold_rank_by_probe_histogram": np.bincount(gold_rank_by_probe,
                                                        minlength=6).tolist()[1:],
            "chance_gold_rank": 3.0,
        },
        "per_head_normalized": [[round(float(normalized[l, h]), 4) for h in range(n_heads)]
                                for l in range(n_layers)],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    p = args.out or f"results/evidence_attention_{args.tag}.json"
    json.dump(rep, open(os.path.join(ROOT, p), "w"), indent=2)

    print(f"\n  span mapping: mean unassigned token fraction "
          f"{rep['span_mapping']['mean_unassigned_token_fraction']}")
    print(f"  gold position histogram {rep['gold_position_histogram']}")
    print(f"  selected 20 heads: mean gold_share {rep['selected_20_heads']['mean_gold_share']:.4f}, "
          f"normalized {rep['selected_20_heads']['mean_normalized']:.4f} "
          f"({rep['selected_20_heads']['percentile_vs_random_draws']:.3f} percentile "
          f"vs random 20-head draws)")
    print(f"  all heads: mean normalized {rep['all_heads_summary']['mean_normalized']:.4f}, "
          f"max {rep['all_heads_summary']['max_normalized']:.4f} "
          f"at L{rep['all_heads_summary']['argmax_layer']}h{rep['all_heads_summary']['argmax_head']}")
    print(f"  overlap(top20 attention, top20 decodability) = {overlap}/20")
    print(f"  position bias (share by slot 1..5) = "
          f"{[round(float(x),3) for x in mean_slot]}")
    print(f"  within-context Spearman(probe, attention) = "
          f"{rep['within_context_agreement']['spearman_probe_vs_attention_mean']:+.4f} "
          f"CI {rep['within_context_agreement']['spearman_ci95']}")
    print(f"\nwrote {p}  ({rep['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
