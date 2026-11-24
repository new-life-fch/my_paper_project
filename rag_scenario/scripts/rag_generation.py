#!/usr/bin/env python3
"""
Real-RAG generation experiment: does forcing attention onto the evidence passage
improve the answer?

Setup
-----
- 300 queries sampled FRESH from MS MARCO v1.1, disjoint from the 1500 queries
  used to fit the probe and select the heads (otherwise the probe condition is
  optimistic).
- Each context = 1 `is_selected` passage + 4 retrieved-but-unselected passages,
  rendered in the RAG-ACT prompt format.
- Gold position is STRATIFIED-RANDOM with a fixed seed: query i puts the evidence
  in slot i mod 5, so each slot holds exactly n/5 golds. That removes the
  position confound in the aggregate comparison while still allowing the
  "evidence is ranked first" (industry-style) subset to be reported separately.

Conditions
----------
  baseline : no intervention
  gold     : attention-logit bias beta on the TRUE evidence span  (oracle upper bound)
  probe    : bias on the passage the head probe picks (deployable: no labels)
  rand     : bias on a random NON-evidence passage (specificity control)

The bias is applied ONLY during the prefill pass (the model reads the prompt
once with boosted attention to the target span, then decodes normally). This is
stated explicitly because "intervention during generation" would mean something
else.

Metrics
-------
EM and F1 exactly as defined in RAG-ACT/RAG/llama_utils.py:499-569 (copied, not
imported: that module imports baukit and a vendored `llama` package at module
level). Query-clustered paired bootstrap gives CIs on the differences vs
baseline. RAG-ACT has NO faithfulness / RAGAS / context-precision metrics, so
none are reported here.

Usage
-----
  # build the eval set only (CPU)
  python rag_scenario/scripts/rag_generation.py --build-only --n-queries 300

  # pilot: a few dozen queries, one beta, baseline + gold
  python rag_scenario/scripts/rag_generation.py --pilot 40 --betas 2 \
      --conditions baseline,gold

  # full run
  python rag_scenario/scripts/rag_generation.py --betas 2,3,4 \
      --conditions baseline,gold,probe,rand
"""
import argparse
import json
import os
import re
import string
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "rag_scenario/results")
SEED = 42
TOPK = 20

# ------------------------------------------------ RAG-ACT prompt (verbatim)
RAG_SYSTEM = "You are a helpful assistant!"
RAG_USER = ("Given the following information: \n{paras}\n\nAnswer the following "
            "question based on the given information or your internal knowledge "
            "with one or few words without the source.\nQuestion: {question}\n"
            "Answer: {answer}")


# ------------------------------------------------ RAG-ACT metrics (verbatim)
def normalize_answer(s: str) -> str:
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def compute_em_f1(pred, gold_list):
    pred_norm = normalize_answer(pred)
    gold_norms = [normalize_answer(g) for g in gold_list]
    em = 1.0 if pred_norm in gold_norms else 0.0

    def f1(a, b):
        a_tokens, b_tokens = a.split(), b.split()
        common = set(a_tokens) & set(b_tokens)
        num_same = sum(min(a_tokens.count(t), b_tokens.count(t)) for t in common)
        if not a_tokens or not b_tokens or num_same == 0:
            return 0.0
        p = num_same / len(a_tokens)
        r = num_same / len(b_tokens)
        return 2 * p * r / (p + r)

    special = {"yes", "no", "noanswer"}
    cands = []
    for g in gold_norms:
        if (pred_norm in special and pred_norm != g) or (g in special and pred_norm != g):
            continue
        cands.append(f1(pred_norm, g))
    return em, (max(cands) if cands else 0.0)


def evaluate_rag_em_f1(predictions, gold_answers_list):
    ems, f1s = [], []
    for pred, golds in zip(predictions, gold_answers_list):
        e, f = compute_em_f1(pred, golds)
        ems.append(e); f1s.append(f)
    return float(np.mean(ems)), float(np.mean(f1s))


def clean_answer_text(gen_str):
    s = gen_str.strip()
    if "Q:" in s:
        s = s.split("Q:")[0].strip()
    if "Answer:" in s:
        try:
            s = s.split("Answer:")[1].strip()
        except Exception:
            pass
    s = s.split("\n")[0].strip()
    return s


# ------------------------------------------------ attention-bias kernel
_STATE = {"bias": None, "layers": set()}


def repeat_kv(h, n_rep):
    if n_rep == 1:
        return h
    b, nk, s, d = h.shape
    return h[:, :, None, :, :].expand(b, nk, n_rep, s, d).reshape(b, nk * n_rep, s, d)


def eager_with_bias(module, query, key, value, attention_mask, scaling,
                    dropout=0.0, **kwargs):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    if _STATE["bias"] is not None and module.layer_idx in _STATE["layers"]:
        b = _STATE["bias"].to(dtype=attn_weights.dtype, device=attn_weights.device)
        attn_weights[:, :, -1, :] = attn_weights[:, :, -1, :] + b
    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32)
    attn_weights = attn_weights.to(query.dtype)
    attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout,
                                              training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    return attn_output.transpose(1, 2).contiguous(), attn_weights


def span_tokens(offsets, span):
    a, b = span
    return [i for i, (s, e) in enumerate(offsets) if s < b and e > a]


def build_eval_set(n_queries, cache, seed, out_path):
    """Sample fresh queries and build stratified-position 5-passage contexts."""
    from datasets import load_dataset

    exclude = set()
    for split in ("train", "val", "test"):
        d = torch.load(os.path.join(cache, f"attn_{split}.pt"), map_location="cpu")
        exclude |= set(d["query_ids"].tolist())
    print(f"excluding {len(exclude)} query ids used for fitting heads/probe")

    ds = load_dataset("microsoft/ms_marco", "v1.1", split="train")
    rng = np.random.default_rng(seed)
    picked = []
    for row in ds:
        if row["query_id"] in exclude:
            continue
        p = row["passages"]
        texts, sel = p["passage_text"], p["is_selected"]
        pos = [i for i, s in enumerate(sel) if s == 1]
        neg = [i for i, s in enumerate(sel) if s == 0]
        if not pos or len(neg) < 4:
            continue
        ans = [a.strip() for a in (row.get("answers") or [])
               if a and a.strip() and a.strip() != "No Answer Present."]
        if not ans:
            continue
        neg_pick = rng.choice(len(neg), size=4, replace=False)
        picked.append({
            "query_id": int(row["query_id"]),
            "query": row["query"],
            "answers": ans,
            "gold_text": texts[pos[0]],
            "neg_texts": [texts[neg[j]] for j in neg_pick],
        })
        if len(picked) >= n_queries:
            break
    print(f"collected {len(picked)} fresh queries")

    # stratified position: query i puts the evidence in slot i mod 5
    items = []
    for i, p in enumerate(picked):
        slot = i % 5
        negs = list(p["neg_texts"])
        rng.shuffle(negs)
        passages = []
        it = iter(negs)
        for s in range(5):
            passages.append(p["gold_text"] if s == slot else next(it))
        items.append({
            "query_id": p["query_id"], "query": p["query"],
            "answers": p["answers"], "passages": passages, "gold_pos": slot,
        })
    hist = np.bincount([it["gold_pos"] for it in items], minlength=5).tolist()
    print(f"gold slot histogram (stratified): {hist}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    json.dump({"seed": seed, "n": len(items), "gold_slot_histogram": hist,
               "items": items}, open(out_path, "w"), indent=1)
    print(f"wrote {out_path}")
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-3B-Instruct")
    ap.add_argument("--cache", default="results/cache/llama32_3b_instruct_q1500_instruct")
    ap.add_argument("--tag", default="llama32_3b_instruct")
    ap.add_argument("--n-queries", type=int, default=300)
    ap.add_argument("--pilot", type=int, default=0,
                    help="use only the first N items (sanity check)")
    ap.add_argument("--betas", default="2")
    ap.add_argument("--conditions", default="baseline,gold,probe,rand")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--eval-set", default=os.path.join(OUT_DIR, "rag_eval_set.json"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    if args.build_only or not os.path.exists(args.eval_set):
        build_eval_set(args.n_queries, os.path.join(ROOT, args.cache),
                       args.seed, args.eval_set)
        if args.build_only:
            return 0
    data = json.load(open(args.eval_set))
    items = data["items"]
    if args.pilot:
        items = items[:args.pilot]
    print(f"[{args.tag}] using {len(items)} contexts")

    sys.path.insert(0, ROOT)
    from src.cache_paths import resolve_cache
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    cache = resolve_cache(os.path.join(ROOT, args.cache))

    # ---------------- rebuild the decodability probe (same as significance.py)
    def load(scheme, split):
        d = torch.load(os.path.join(cache, f"{scheme}_{split}.pt"), map_location="cpu")
        return (d["acts"].to(torch.float32).numpy(), d["labels"].numpy())
    Atr, ytr = load("attn", "train")
    Ava, yva = load("attn", "val")
    Ate, yte = load("attn", "test")
    from joblib import Parallel, delayed
    nj = max(1, min(16, os.cpu_count() or 4))

    def lr(penalty="l2"):
        return LogisticRegression(penalty=penalty, C=1.0,
                                  solver="lbfgs" if penalty == "l2" else "liblinear",
                                  max_iter=3000, class_weight="balanced",
                                  random_state=42)

    def hauc(h):
        m = lr("l1").fit(Atr[:, h, :], ytr)
        return roc_auc_score(yva, m.predict_proba(Ava[:, h, :])[:, 1])
    vaucs = np.array(Parallel(n_jobs=nj)(delayed(hauc)(h) for h in range(Atr.shape[1])))
    sel_decod = np.argsort(vaucs)[::-1][:TOPK]
    feats = lambda X: np.concatenate([X[:, h, :] for h in sel_decod], axis=1)
    probe = lr().fit(feats(Atr), ytr)
    print(f"[{args.tag}] decodability probe test AUC = "
          f"{roc_auc_score(yte, probe.predict_proba(feats(Ate))[:, 1]):.4f}")

    # attention-head set from the rag_scenario measurement
    ev = json.load(open(os.path.join(
        ROOT, f"rag_scenario/results/evidence_attention_{args.tag}.json")))
    attn_layers = ev["attention20"]["layers"]
    attn_heads = ev["attention20"]["heads"]
    by_layer = {}
    for L, H in zip(attn_layers, attn_heads):
        by_layer.setdefault(L, []).append(H)
    edit_layer = max(by_layer, key=lambda L: len(by_layer[L]))
    edit_heads = sorted(by_layer[edit_layer])
    print(f"[{args.tag}] editing L{edit_layer} heads {edit_heads} "
          f"(largest layer of the attention-selected set)")

    # ---------------- model
    tok = AutoTokenizer.from_pretrained(args.model)
    # LLaMA-3 has no pad token. Keep RIGHT padding: the probe reads the last real
    # token, located as (attention_mask.sum()-1), which is only correct when the
    # real tokens start at position 0 and pads trail.
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map="auto", dtype=torch.float16,
        attn_implementation="eager")
    ALL_ATTENTION_FUNCTIONS.register("eager_bias", eager_with_bias)
    model.config._attn_implementation = "eager_bias"
    model.eval()
    dev = next(model.model.parameters()).device
    n_heads = model.config.num_attention_heads
    eos_ids = {tok.eos_token_id}

    def render(item):
        """Full prompt text and each passage's character span within it."""
        paras, meta = [], []
        for k, p in enumerate(item["passages"]):
            paras.append(f"Passage-{k+1}: {p}")
        body = "\n".join(paras)
        user = RAG_USER.format(paras=body, question=item["query"], answer="")
        msgs = [{"role": "system", "content": RAG_SYSTEM},
                {"role": "user", "content": user}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        spans, cur = [], 0
        for p in item["passages"]:
            i = text.index(p, cur)
            spans.append((i, i + len(p)))
            cur = i + len(p)
        return text, spans

    # ---------------- probe scores for the 5 passages (isolated forwards)
    def canonical(q, p):
        return (f"Document: {p}\nQuestion: {q}\n"
                f"Is the document relevant to the question? Answer:")

    def probe_scores(item):
        """Probe score for each of the 5 passages, from ISOLATED single-passage
        forwards (the prompt the probe was trained on), not from the 5-passage
        context. One batched forward, capturing only the layers that hold
        selected heads."""
        prompts = [canonical(item["query"], p) for p in item["passages"]]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=512).to(dev)
        layers = sorted({int(s) // n_heads for s in sel_decod})
        caps = {L: {} for L in layers}
        handles = []

        def make(L):
            def f(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                B = h.shape[0]
                idx = (enc["attention_mask"].sum(dim=1) - 1).to(h.device)
                hm = h.reshape(B, h.shape[1], n_heads, -1)
                caps[L]["v"] = hm[torch.arange(B, device=h.device), idx, :, :]
                return out
            return f

        for L in layers:
            handles.append(model.model.layers[L].self_attn.o_proj.register_forward_hook(make(L)))
        with torch.no_grad():
            model(**enc)
        for hd in handles:
            hd.remove()
        per_layer = {L: caps[L]["v"].detach().float().cpu().numpy() for L in layers}
        cols = []
        for flat in sel_decod:
            L, h = int(flat) // n_heads, int(flat) % n_heads
            cols.append(per_layer[L][:, h, :])
        X = np.concatenate(cols, axis=1)
        return probe.decision_function(X).tolist()

    # ---------------- generation (prefill with bias, then greedy decode)
    def generate(item, target_span, beta):
        text, spans = render(item)
        enc = tok(text, return_tensors="pt", return_offsets_mapping=True).to(dev)
        offsets = enc.pop("offset_mapping")[0].tolist()
        bias = None
        if target_span is not None and beta:
            st = span_tokens(offsets, target_span)
            if st:
                bias = torch.zeros(n_heads, enc["input_ids"].shape[1])
                for h in edit_heads:
                    bias[h, st] = beta
        _STATE["bias"] = bias
        _STATE["layers"] = {edit_layer} if bias is not None else set()
        with torch.no_grad():
            out = model(**enc, use_cache=True)
        _STATE["bias"] = None
        _STATE["layers"] = set()
        past = out.past_key_values
        logits = out.logits[:, -1, :]
        attn = enc["attention_mask"]
        gen = []
        for _ in range(args.max_new_tokens):
            nxt = logits.argmax(-1, keepdim=True)
            if int(nxt) in eos_ids:
                break
            gen.append(nxt)
            attn = torch.cat([attn, torch.ones_like(nxt)], dim=1)
            with torch.no_grad():
                out = model(input_ids=nxt, attention_mask=attn,
                            past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
        if not gen:
            return ""
        return tok.decode(torch.cat(gen, dim=1)[0], skip_special_tokens=True)

    # ---------------- run conditions
    betas = [float(b) for b in args.betas.split(",") if b.strip()]
    conds = [c for c in args.conditions.split(",") if c]
    rng = np.random.default_rng(args.seed + 1)

    # probe picks + random control span, computed once per item
    picks, rnds = [], []
    for it in items:
        sc = probe_scores(it)
        picks.append(int(np.argmax(sc)))
        others = [k for k in range(5) if k != it["gold_pos"]]
        rnds.append(int(rng.choice(others)))

    results = {}
    preds_store = {}
    for cond in conds:
        for beta in ([0.0] if cond == "baseline" else betas):
            key = f"{cond}" if cond == "baseline" else f"{cond}_beta{beta:g}"
            preds = []
            tt = time.time()
            for i, it in enumerate(items):
                if cond == "baseline":
                    span = None
                elif cond == "gold":
                    span = None  # computed inside from spans
                # target span needs render(); do it here for all conditions
                if cond == "baseline":
                    txt = generate(it, None, 0.0)
                else:
                    _, sp = render(it)
                    if cond == "gold":
                        span = sp[it["gold_pos"]]
                    elif cond == "probe":
                        span = sp[picks[i]]
                    else:
                        span = sp[rnds[i]]
                    txt = generate(it, span, beta)
                preds.append(clean_answer_text(txt))
                if (i + 1) % 10 == 0:
                    print(f"    {key}: {i+1}/{len(items)}", flush=True)
            em, f1 = evaluate_rag_em_f1(preds, [it["answers"] for it in items])
            results[key] = {"EM": round(em, 4), "F1": round(f1, 4),
                            "seconds": round(time.time() - tt, 1)}
            preds_store[key] = preds
            print(f"  {key}: EM {em:.4f}  F1 {f1:.4f}  ({results[key]['seconds']}s)")

    # query-clustered paired bootstrap vs baseline
    base = preds_store.get("baseline")
    boot = {}
    if base:
        rng2 = np.random.default_rng(args.seed + 2)
        n = len(items)
        idxs = [rng2.integers(0, n, n) for _ in range(2000)]
        golds = [it["answers"] for it in items]
        def stat(preds, idx):
            e, f = evaluate_rag_em_f1([preds[i] for i in idx], [golds[i] for i in idx])
            return e, f
        b_em, b_f1 = [], []
        for idx in idxs:
            e, f = stat(base, idx); b_em.append(e); b_f1.append(f)
        b_em, b_f1 = np.array(b_em), np.array(b_f1)
        for key, preds in preds_store.items():
            if key == "baseline":
                continue
            de, df = [], []
            for idx in idxs:
                e, f = stat(preds, idx)
                de.append(e); df.append(f)
            de, df = np.array(de) - b_em, np.array(df) - b_f1
            boot[key] = {
                "dEM": round(float(de.mean()), 4),
                "dEM_ci95": [round(float(np.percentile(de, 2.5)), 4),
                             round(float(np.percentile(de, 97.5)), 4)],
                "dF1": round(float(df.mean()), 4),
                "dF1_ci95": [round(float(np.percentile(df, 2.5)), 4),
                             round(float(np.percentile(df, 97.5)), 4)],
                "p_dEM_le0": round(float((de <= 0).mean()), 4),
            }
            print(f"  {key} vs baseline: dEM {boot[key]['dEM']:+.4f} "
                  f"CI {boot[key]['dEM_ci95']}  dF1 {boot[key]['dF1']:+.4f} "
                  f"CI {boot[key]['dF1_ci95']}")

    rep = {
        "tag": args.tag, "model": args.model, "n_items": len(items),
        "gold_slot_histogram": np.bincount([it["gold_pos"] for it in items],
                                           minlength=5).tolist(),
        "betas": betas, "conditions": conds,
        "max_new_tokens": args.max_new_tokens,
        "edit_layer": edit_layer, "edit_heads": edit_heads,
        "probe_test_auc": None,
        "protocol": "RAG-ACT prompt and EM/F1 (llama_utils.py:499-569); gold "
                    "position stratified-random by seed; attention bias applied "
                    "during the prefill pass only, then greedy decode.",
        "results": results, "vs_baseline": boot,
        "examples": {k: preds_store[k][:10] for k in preds_store},
        "gold_answers": [it["answers"] for it in items[:10]],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    p = args.out or os.path.join(OUT_DIR, f"rag_generation_{args.tag}_pilot{args.pilot or 'full'}.json")
    json.dump(rep, open(p, "w"), indent=2)
    print(f"\nwrote {p}  ({rep['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
