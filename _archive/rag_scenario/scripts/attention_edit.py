#!/usr/bin/env python3
"""
Scheme B: causal intervention in ATTENTION space (not activation space).

Question
--------
Can forcing the model to attend to the evidence passage make it actually use it?
The endpoint asked for first is the cheaper one: how much does the evidence' share
of attention change, at the layer we edit and -- more importantly -- at LATER
layers (propagation). A change confined to the edited layer is mechanical and
tells us nothing about control.

Why attention editing rather than adding a vector to o_proj
-----------------------------------------------------------
Attention is decided by q.k, so adding anything to the projection OUTPUT cannot
change the same layer's softmax. An output-space intervention can only reach
attention indirectly, through later layers. Editing the attention logits before
the softmax is the direct instrument for "make it look there", and it isolates
the causal question from the representation question.

Implementation
--------------
`ALL_ATTENTION_FUNCTIONS.register` lets us swap the attention kernel. The custom
kernel adds beta to the logits of the evidence passage's key positions, for the
SELECTED heads only, at the FINAL query row (the position that decides what to
generate). Everything else -- causal mask, scaling, softmax, dropout -- is
unchanged, so the only difference from the baseline pass is that one bias.

Conditions
----------
  gold        : bias on the evidence span
  random_span : bias on a random non-evidence span of the same token length
                (specificity: does boosting ANY span propagate the same way?)
  random_heads: bias on the evidence span but on a random set of heads
                (does the effect depend on the selected set?)

Heads come from `evidence_attention_<tag>.json`, which selects them on VALIDATION
contexts by evidence attention. Measurement is on TEST contexts.

Usage:
  python scripts/attention_edit.py --model meta-llama/Llama-3.2-3B \
      --cache results/cache/llama32_3b_q1500_instruct --tag llama32_3b
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
SEED = 42
TOPK = 20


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


def repeat_kv(h, n_rep):
    if n_rep == 1:
        return h
    b, nk, s, d = h.shape
    return h[:, :, None, :, :].expand(b, nk, n_rep, s, d).reshape(b, nk * n_rep, s, d)


_STATE = {"bias": None, "layers": set(), "all_rows": False}


def eager_with_bias(module, query, key, value, attention_mask, scaling,
                    dropout=0.0, **kwargs):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    if _STATE["bias"] is not None and module.layer_idx in _STATE["layers"]:
        b = _STATE["bias"].to(dtype=attn_weights.dtype, device=attn_weights.device)
        if _STATE["all_rows"]:
            # Bias every query row. This is the version that can change the
            # REPRESENTATION of the evidence passage itself (a position's output
            # depends on its own attention row), so it is the only version that
            # can in principle propagate. Editing just the last row cannot: the
            # passage representations are already fixed by the time the final
            # position is computed, which is why propagation measured ~0.
            attn_weights = attn_weights + b[:, None, :]
        else:
            attn_weights[:, :, -1, :] = attn_weights[:, :, -1, :] + b
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32)
    attn_weights = attn_weights.to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout,
                                        training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


def gold_share_at(A, gold_idx, all_pass, spans_idx):
    """Share of passage attention on the evidence span, for one [H,S] row."""
    sub = A[:, all_pass]
    pm = sub.sum(axis=1)
    gm = A[:, gold_idx].sum(axis=1)
    return np.divide(gm, pm, out=np.zeros_like(gm), where=pm > 0), gm, pm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-contexts", type=int, default=100)
    ap.add_argument("--betas", default="2,4")
    ap.add_argument("--all-rows", action="store_true",
                    help="apply the bias to every query row instead of only the final one")
    ap.add_argument("--n-layers", type=int, default=2,
                    help="edit the N layers holding the most selected heads")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    sys.path.insert(0, ROOT)
    from src.cache_paths import resolve_cache
    from src.data import load_ms_marco, split_by_query
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    cache = resolve_cache(args.cache)
    meta = json.load(open(os.path.join(cache, "meta.json")))

    evp = os.path.join(ROOT, f"rag_scenario/results/evidence_attention_{args.tag}.json")
    if not os.path.exists(evp):
        raise SystemExit(f"{evp} missing -- run scripts/evidence_attention.py first")
    ev = json.load(open(evp))
    sel_layers = ev["attention20"]["layers"]
    sel_heads = ev["attention20"]["heads"]
    print(f"[{args.tag}] using the evidence-attention head set from {os.path.basename(evp)}")
    print(f"[{args.tag}] attn-20 normalized (test) = "
          f"{ev['attention20']['mean_norm_balanced_test']:.3f}; "
          f"identification top-1 = "
          f"{ev['identification']['attention20']['top1_accuracy']:.3f}")

    # layers to edit, and which heads live there
    by_layer = {}
    for L, H in zip(sel_layers, sel_heads):
        by_layer.setdefault(L, []).append(H)
    layers_sorted = sorted(by_layer, key=lambda L: -len(by_layer[L]))[:args.n_layers]
    print(f"[{args.tag}] editing layers {layers_sorted} "
          f"(heads per layer {[len(by_layer[L]) for L in layers_sorted]})")

    d = torch.load(os.path.join(cache, "attn_test.pt"), map_location="cpu")
    yte = d["labels"].numpy(); qte = d["query_ids"].numpy()
    samples = load_ms_marco(n_queries=int(meta.get("n_queries", 1500)),
                            max_passages_per_query=5, seed=int(meta.get("seed", 42)))
    _, _, te_s = split_by_query(samples, seed=int(meta.get("seed", 42)))
    if len(te_s) != len(yte):
        raise SystemExit("row mismatch")

    by_q = {}
    for i, (q, y) in enumerate(zip(qte, yte)):
        by_q.setdefault(int(q), []).append((i, int(y)))
    # NB: the generator must sum `yy`; writing `sum(y for _, yy in rr)` silently
    # sums the leftover outer variable `y` (a genexp only binds its own targets),
    # which made every query ineligible.
    elig = [q for q, rr in by_q.items()
            if sum(yy for _, yy in rr) == 1 and len(rr) == 5]
    elig.sort()
    rng = np.random.default_rng(args.seed)
    ctxs = []
    for q in elig:
        rr = by_q[q]
        order = rng.permutation(len(rr))
        rr = [rr[i] for i in order]
        ctxs.append({"rows": [r for r, _ in rr],
                     "labels": [yy for _, yy in rr],
                     "passages": [te_s[r]["passage"] for r, _ in rr],
                     "query": te_s[rr[0][0]]["query"],
                     "gold_idx": int(np.argmax([yy for _, yy in rr]))})
    ctxs = ctxs[:args.n_contexts]
    print(f"[{args.tag}] {len(ctxs)} test contexts")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    _dt = torch.float16 if args.dtype == "float16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map="auto", dtype=_dt, attn_implementation="eager")
    ALL_ATTENTION_FUNCTIONS.register("eager_bias", eager_with_bias)
    model.config._attn_implementation = "eager_bias"
    model.eval()
    n_layers = model.config.num_hidden_layers
    n_heads = model.config.num_attention_heads
    print(f"[{args.tag}] {n_layers}L x {n_heads}H; kernel = eager_bias")

    betas = [float(b) for b in args.betas.split(",")]
    _STATE["all_rows"] = bool(args.all_rows)

    # per-context prep
    prepared = []
    for c in ctxs:
        text, spans = build_context(c["passages"], c["query"])
        enc = tok(text, return_tensors="pt", return_offsets_mapping=True,
                  truncation=True, max_length=2048)
        offsets = enc.pop("offset_mapping")[0].tolist()
        pspans = [span_tokens(offsets, sp) for sp in spans[:5]]
        if any(len(s) == 0 for s in pspans):
            continue
        all_pass = sorted({i for s in pspans for i in s})
        # a random non-gold span of the SAME token length, for the control
        gold = pspans[c["gold_idx"]]
        others = [s for k, s in enumerate(pspans) if k != c["gold_idx"]]
        pick = others[rng.integers(0, len(others))]
        rand_span = list(np.array(pick)[:len(gold)])
        prepared.append({"enc": {k: v.to(model.device) for k, v in enc.items()},
                         "gold": gold, "rand_span": rand_span,
                         "all_pass": all_pass, "n": len(gold)})
    print(f"[{args.tag}] {len(prepared)} contexts prepared")

    # baseline: no bias at all
    base, base_lp = [], []
    for p in prepared:
        with torch.no_grad():
            out = model(**p["enc"], output_attentions=True)
        base.append({L: gold_share_at(out.attentions[L][0, :, -1, :]
                                      .float().cpu().numpy(),
                                      p["gold"], p["all_pass"], None)[0]
                     for L in sorted(set(layers_sorted) | {n_layers - 1})})
        base_lp.append(torch.log_softmax(out.logits[0, -1, :].float(), dim=-1).cpu())
        del out
    print("  baseline computed")

    results = {}
    for L in layers_sorted:
        res = {}
        for beta in betas:
            # gold condition
            g = []
            for p in prepared:
                S = p["enc"]["input_ids"].shape[1]
                b = torch.zeros(n_heads, S)
                for h in by_layer[L]:
                    b[h, p["gold"]] = beta
                _STATE["bias"] = b; _STATE["layers"] = {L}
                with torch.no_grad():
                    out = model(**p["enc"], output_attentions=True)
                A_t = out.attentions[L][0, :, -1, :].float().cpu().numpy()
                A_f = out.attentions[n_layers - 1][0, :, -1, :].float().cpu().numpy()
                st, _, _ = gold_share_at(A_t, p["gold"], p["all_pass"], None)
                sf, _, _ = gold_share_at(A_f, p["gold"], p["all_pass"], None)
                lp = torch.log_softmax(out.logits[0, -1, :].float(), dim=-1).cpu()
                kl = float((lp.exp() * (lp - base_lp[len(g)])).sum())
                top1_same = bool(int(lp.argmax()) == int(base_lp[len(g)].argmax()))
                g.append((st, sf, kl, top1_same))
                del out
            # random-span control at the same layer/heads/beta
            r = []
            for p in prepared:
                S = p["enc"]["input_ids"].shape[1]
                b = torch.zeros(n_heads, S)
                for h in by_layer[L]:
                    b[h, p["rand_span"]] = beta
                _STATE["bias"] = b; _STATE["layers"] = {L}
                with torch.no_grad():
                    out = model(**p["enc"], output_attentions=True)
                A_t = out.attentions[L][0, :, -1, :].float().cpu().numpy()
                A_f = out.attentions[n_layers - 1][0, :, -1, :].float().cpu().numpy()
                st, _, _ = gold_share_at(A_t, p["gold"], p["all_pass"], None)
                sf, _, _ = gold_share_at(A_f, p["gold"], p["all_pass"], None)
                lp = torch.log_softmax(out.logits[0, -1, :].float(), dim=-1).cpu()
                kl = float((lp.exp() * (lp - base_lp[len(r)])).sum())
                top1_same = bool(int(lp.argmax()) == int(base_lp[len(r)].argmax()))
                r.append((st, sf, kl, top1_same))
                del out
            _STATE["bias"] = None; _STATE["layers"] = set()
            hs = by_layer[L]

            def mean_over(recs, idx, heads):
                return float(np.mean([recs[i][idx][h] for i in range(len(recs))
                                      for h in heads]))

            def mean_all(recs, idx):
                return float(np.mean([recs[i][idx][h] for i in range(len(recs))
                                      for h in range(n_heads)]))
            res[f"beta={beta}"] = {
                "target_layer_share_gold": round(mean_over(g, 0, hs), 5),
                "target_layer_share_randspan": round(mean_over(r, 0, hs), 5),
                "final_layer_share_gold_same_slots": round(mean_over(g, 1, hs), 5),
                "final_layer_share_randspan_same_slots": round(mean_over(r, 1, hs), 5),
                "final_layer_share_gold_all_heads": round(mean_all(g, 1), 5),
                "final_layer_share_randspan_all_heads": round(mean_all(r, 1), 5),
                # output side: does the intervention change what the model would
                # generate next, even though final-layer attention barely moves?
                "kl_vs_baseline_gold": round(float(np.mean([x[2] for x in g])), 6),
                "kl_vs_baseline_randspan": round(float(np.mean([x[2] for x in r])), 6),
                "top1_agreement_gold": round(float(np.mean([x[3] for x in g])), 4),
                "top1_agreement_randspan": round(float(np.mean([x[3] for x in r])), 4),
            }
            c = res[f"beta={beta}"]
            print(f"  L{L} beta={beta}: target-layer gold {c['target_layer_share_gold']:.4f} "
                  f"(rand {c['target_layer_share_randspan']:.4f}) | "
                  f"final-layer gold {c['final_layer_share_gold_all_heads']:.4f} "
                  f"(rand {c['final_layer_share_randspan_all_heads']:.4f})")
        results[f"L{L}"] = {
            "heads": sorted(by_layer[L]),
            "baseline_target_layer_share": round(float(np.mean(
                [base[i][L][h] for i in range(len(base)) for h in by_layer[L]])), 5),
            "baseline_final_layer_share_same_slots": round(float(np.mean(
                [base[i][n_layers - 1][h] for i in range(len(base))
                 for h in by_layer[L]])), 5),
            "baseline_final_layer_share_all_heads": round(float(np.mean(
                [base[i][n_layers - 1][h] for i in range(len(base))
                 for h in range(n_heads)])), 5),
            "conditions": res}

    # ---- combined condition: bias every selected layer at once ---------------
    # One layer's change can be absorbed by the next; this is the strongest
    # version of "force attention to the evidence throughout the stack".
    all_layers = {L: by_layer[L] for L in layers_sorted}
    comb = {}
    for beta in betas:
        g, r = [], []
        for p in prepared:
            S = p["enc"]["input_ids"].shape[1]
            for span_key, sink in (("gold", g), ("rand_span", r)):
                b = torch.zeros(n_heads, S)
                for L, hs in all_layers.items():
                    for h in hs:
                        b[h, p[span_key]] = beta
                _STATE["bias"] = b; _STATE["layers"] = set(all_layers)
                with torch.no_grad():
                    out = model(**p["enc"], output_attentions=True)
                A_f = out.attentions[n_layers - 1][0, :, -1, :].float().cpu().numpy()
                sf, _, _ = gold_share_at(A_f, p["gold"], p["all_pass"], None)
                lp = torch.log_softmax(out.logits[0, -1, :].float(), dim=-1).cpu()
                ref = base_lp[len(sink)]
                kl = float((lp.exp() * (lp - ref)).sum())
                sink.append((sf, kl, bool(int(lp.argmax()) == int(ref.argmax()))))
                del out
        _STATE["bias"] = None; _STATE["layers"] = set()
        comb[f"beta={beta}"] = {
            "final_layer_share_gold_all_heads": round(float(np.mean(
                [x[0][h] for x in g for h in range(n_heads)])), 5),
            "final_layer_share_randspan_all_heads": round(float(np.mean(
                [x[0][h] for x in r for h in range(n_heads)])), 5),
            "kl_vs_baseline_gold": round(float(np.mean([x[1] for x in g])), 6),
            "kl_vs_baseline_randspan": round(float(np.mean([x[1] for x in r])), 6),
            "top1_agreement_gold": round(float(np.mean([x[2] for x in g])), 4),
        }
        print(f"  ALL LAYERS beta={beta}: final-layer gold "
              f"{comb[f'beta={beta}']['final_layer_share_gold_all_heads']:.4f} "
              f"(rand {comb[f'beta={beta}']['final_layer_share_randspan_all_heads']:.4f}) "
              f"KL {comb[f'beta={beta}']['kl_vs_baseline_gold']:.4f}")

    rep = {
        "tag": args.tag, "model": args.model,
        "n_contexts": len(prepared),
        "n_layers_model": n_layers, "n_heads_model": n_heads,
        "head_set": "evidence-attention top-20 (selected on VAL)",
        "n_heads_in_set": len(sel_layers),
        "protocol": "additive bias beta on the evidence span's attention logits, "
                    "before softmax, at the FINAL query row, for the selected "
                    "heads at the edited layer; causal mask/scaling/softmax "
                    "otherwise unchanged. Endpoints: gold attention share at the "
                    "edited layer (mechanical) and at the final layer "
                    "(propagation). Controls: same bias on a random non-evidence "
                    "span of equal length.",
        "betas": betas,
        "scope": "all query rows" if args.all_rows else "final query row only",
        "edited_layers": layers_sorted,
        "results": results,
        "combined_all_layers": comb,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    p = args.out or f"rag_scenario/results/attention_edit_{args.tag}.json"
    json.dump(rep, open(os.path.join(ROOT, p), "w"), indent=2)
    print(f"\nwrote {p}  ({rep['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
