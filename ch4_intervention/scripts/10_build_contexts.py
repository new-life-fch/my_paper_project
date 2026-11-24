#!/usr/bin/env python
"""10_build_contexts.py — MS MARCO v1.1 -> 5 段上下文（1 金 + 4 同 query 难负例）

规则（见 PLAN.md §3.2 / §3.4）：
  * 只要"恰好 1 个 is_selected 段"的 query，且段落总数 >= 5；
  * 金标段必须包含全部答案内容词（coverage == 1.0）；
  * 噪声纯度：4 个未选中段里只要有一个也包含全部答案词（coverage >= 0.9）就整条丢弃；
  * 与第三章的 1,500 个 query 完全不相交（复现第四章前那次的 random.sample(seed=42)）；
  * 金标位置在 5 个槽位上分层（round-robin），记录真实位置。

输出：
  data/contexts_{split}.jsonl   split in {test, val, train}
  data/build_stats.json
  data/samples/20.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from datasets import load_dataset

STOP = set(
    "a an the of in on at to for and or is are was were be been it its this that with as by from "
    "what which who whom when where why how did does do has have had".split()
)


def content_tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1]


def coverage(answer_tokens: list[str], passage: str) -> float:
    """答案内容词被段落覆盖的比例（0..1）。"""
    if not answer_tokens:
        return 0.0
    pt = set(re.findall(r"[a-z0-9]+", passage.lower()))
    return sum(w in pt for w in answer_tokens) / len(answer_tokens)


def ch3_query_ids(ds, n_queries: int = 1500, seed: int = 42) -> set[int]:
    """复现第三章 data.load_ms_marco 的抽样（random.sample，同一 seed）。"""
    rng_state = random.getstate()
    random.seed(seed)
    idx = random.sample(range(len(ds)), n_queries)
    random.setstate(rng_state)
    return {int(ds[i]["query_id"]) for i in idx}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--n-test", type=int, default=3450)
    ap.add_argument("--n-val", type=int, default=700)
    ap.add_argument("--n-train", type=int, default=4500)
    ap.add_argument("--n-noise", type=int, default=4)
    ap.add_argument("--noise-cov-threshold", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--limit-scan", type=int, default=0, help="只扫前 N 行（调试用，0=全量）")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("microsoft/ms_marco", "v1.1", split="train")
    n_rows = len(ds) if not args.limit_scan else min(args.limit_scan, len(ds))
    print(f"[load] rows={n_rows}", flush=True)

    ch3 = ch3_query_ids(ds)
    print(f"[ch3] excluded queries={len(ch3)}", flush=True)

    cands: list[dict] = []
    drop = Counter()
    for i in range(n_rows):
        r = ds[i]
        qid = int(r["query_id"])
        if qid in ch3:
            drop["ch3_overlap"] += 1
            continue
        sel = list(r["passages"]["is_selected"])
        texts = list(r["passages"]["passage_text"])
        if sum(sel) != 1:
            drop["not_exactly_one_gold"] += 1
            continue
        if len(texts) < 1 + args.n_noise:
            drop["too_few_passages"] += 1
            continue
        answers = [a.strip() for a in r["answers"] if a and a.strip()]
        if not answers:
            drop["no_answer"] += 1
            continue

        ans_toks = content_tokens(answers[0])
        if not ans_toks:
            drop["answer_no_tokens"] += 1
            continue

        g = sel.index(1)
        gold = texts[g]
        cov_gold = coverage(ans_toks, gold)
        if cov_gold < 1.0:
            drop["gold_missing_answer"] += 1
            continue

        noise_pool = [j for j in range(len(texts)) if j != g]
        rng = random.Random(args.seed * 1_000_003 + qid)
        pick = rng.sample(noise_pool, args.n_noise)
        cov_noise = [coverage(ans_toks, texts[j]) for j in pick]
        if max(cov_noise) >= args.noise_cov_threshold:
            drop["noise_contains_answer"] += 1
            continue

        cands.append(
            {
                "query_id": qid,
                "query": r["query"],
                "query_type": r["query_type"],
                "answers": answers,
                "gold": gold,
                "noise": [texts[j] for j in pick],
                "cov_gold": cov_gold,
                "cov_noise_max": max(cov_noise),
                "n_unselected": len(noise_pool),
            }
        )

    print(f"[scan] candidates={len(cands)}  drops={dict(drop)}", flush=True)
    need = args.n_test + args.n_val + args.n_train
    if len(cands) < need:
        raise SystemExit(f"not enough candidates: {len(cands)} < {need}")

    random.Random(args.seed).shuffle(cands)
    splits = {
        "test": cands[: args.n_test],
        "val": cands[args.n_test : args.n_test + args.n_val],
        "train": cands[args.n_test + args.n_val : args.n_test + args.n_val + args.n_train],
    }

    stats = {
        "rows_scanned": n_rows,
        "excluded_ch3_queries": len(ch3),
        "candidates": len(cands),
        "drops": dict(drop),
        "splits": {},
    }

    for name, items in splits.items():
        path = out / f"contexts_{name}.jsonl"
        slot_counter: Counter = Counter()
        with path.open("w", encoding="utf-8") as f:
            for k, c in enumerate(items):
                slot = k % 5  # 金标位置分层
                passages = [None] * 5
                passages[slot] = {"text": c["gold"], "is_selected": 1}
                noise = list(c["noise"])
                it = iter(noise)
                for s in range(5):
                    if s != slot:
                        passages[s] = {"text": next(it), "is_selected": 0}
                rec = {
                    "query_id": c["query_id"],
                    "query": c["query"],
                    "query_type": c["query_type"],
                    "answers": c["answers"],
                    "passages": passages,
                    "gold_slot": slot,
                    "cov_gold": round(c["cov_gold"], 4),
                    "cov_noise_max": round(c["cov_noise_max"], 4),
                    "n_unselected": c["n_unselected"],
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                slot_counter[slot] += 1
        stats["splits"][name] = {"n": len(items), "gold_slots": dict(sorted(slot_counter.items()))}
        print(f"[write] {path} n={len(items)} slots={dict(sorted(slot_counter.items()))}", flush=True)

    ans_words = [len(c["answers"][0].split()) for c in cands[:5000]]
    stats["answer_words"] = {
        "mean": round(sum(ans_words) / len(ans_words), 2),
        "median": sorted(ans_words)[len(ans_words) // 2],
    }
    (out / "build_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))

    sample_path = out / "samples" / "20.jsonl"
    sample_path.parent.mkdir(exist_ok=True)
    with sample_path.open("w", encoding="utf-8") as f:
        for line in (out / "contexts_test.jsonl").read_text(encoding="utf-8").split("\n")[:20]:
            if not line.strip():
                continue
            f.write(line + "\n")
    print(f"[done] stats -> {out/'build_stats.json'}", flush=True)


if __name__ == "__main__":
    main()
