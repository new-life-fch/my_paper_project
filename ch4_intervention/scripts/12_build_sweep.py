#!/usr/bin/env python
"""12_build_sweep.py — 噪声扫描用的上下文（固定 1 个金标段，改变总段数）

对测试集中已规范化的 query，重取 MS MARCO 原始行，构造 n ∈ {1,2,3,5,9} 段上下文：
  1 金 + (n-1) 个同 query 的未选中段；金标位置按 n 分层随机。
n=1 对应 r=0%，n=5 对应 r=80%（主实验），n=9 对应 r≈89%。

产物：data/contexts_sweep_n{n}.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

NS = [1, 2, 3, 5, 9]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--n-queries", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()

    data = Path(args.data)
    rows = [
        json.loads(l)
        for l in (data / "contexts_test.jsonl").read_text(encoding="utf-8").split("\n")
        if l.strip()
    ]
    ans = {}
    for l in (data / "answers.jsonl").read_text(encoding="utf-8").split("\n"):
        if l.strip():
            r = json.loads(l)
            if r.get("answerable") is True:
                ans[int(r["query_id"])] = r
    pool = [r for r in rows if int(r["query_id"]) in ans]
    random.Random(args.seed).shuffle(pool)
    pool = pool[: args.n_queries]
    print(f"[pool] {len(pool)} queries with canonical answers")

    ids = {int(r["query_id"]) for r in pool}
    ds = load_dataset("microsoft/ms_marco", "v1.1", split="train")
    raw = {}
    for i in range(len(ds)):
        r = ds[i]
        qid = int(r["query_id"])
        if qid in ids:
            raw[qid] = r
        if len(raw) == len(ids):
            break
    print(f"[raw] matched {len(raw)}/{len(ids)}")

    for n in NS:
        path = data / f"contexts_sweep_n{n}.jsonl"
        slot_counts = {}
        written = 0
        with path.open("w", encoding="utf-8") as f:
            for k, rec in enumerate(pool):
                qid = int(rec["query_id"])
                r = raw.get(qid)
                if r is None:
                    continue
                sel = list(r["passages"]["is_selected"])
                texts = list(r["passages"]["passage_text"])
                g = sel.index(1)
                gold = texts[g]
                noise = [t for j, t in enumerate(texts) if j != g]
                if len(noise) < n - 1:
                    continue
                rng = random.Random(args.seed * 7919 + qid)
                pick = rng.sample(noise, n - 1)
                slot = k % min(n, 5) if n > 1 else 0
                passages = [{"text": t, "is_selected": 0} for t in pick]
                passages.insert(slot, {"text": gold, "is_selected": 1})
                slot_counts[slot] = slot_counts.get(slot, 0) + 1
                f.write(
                    json.dumps(
                        {
                            "query_id": qid,
                            "query": rec["query"],
                            "query_type": rec.get("query_type", ""),
                            "answers": rec["answers"],
                            "passages": passages,
                            "gold_slot": slot,
                            "n_passages": n,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                written += 1
        print(f"[save] {path} n={written} slots={slot_counts}")


if __name__ == "__main__":
    main()
