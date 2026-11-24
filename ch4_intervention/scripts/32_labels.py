#!/usr/bin/env python
"""32_labels.py — 三层筛选标签（L0 干净上下文答对 / L1 噪声下对错）

输入
  data/answers.jsonl                      规范化答案
  results/score/<tag>_clean_strict_a0.0.jsonl
  results/score/<tag>_rag_strict_a0.0.jsonl
输出
  data/labels_<split>.jsonl  {query_id, l0, y, f1_clean, f1_rag, pred_clean, pred_rag}
  data/label_stats.json

判"答对"的口径：EM==1 或 F1 >= --f1-thresh（默认 0.75，近似匹配）。
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path


def load_score(path: Path) -> dict[int, dict]:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            r = json.loads(line)
            out[int(r["query_id"])] = r
    return out


def is_correct(rec: dict | None, thresh: float) -> bool:
    """correct 由 31_score.py 给出：EM 或 F1>=0.75 或答案短语被完整包含。"""
    if not rec:
        return False
    return bool(rec.get("correct"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--scores", default="results/score")
    ap.add_argument("--tag", default="llama32_3b_inst")
    ap.add_argument("--splits", default="val,test,train")
    ap.add_argument("--f1-thresh", type=float, default=0.75)
    args = ap.parse_args()

    data = Path(args.data)
    print(f"[score dir] {args.scores}")

    stats = {}
    for split in args.splits.split(","):
        split = split.strip()
        clean = load_score(Path(args.scores) / f"{args.tag}_{split}_clean_strict_a0.0.jsonl")
        rag = load_score(Path(args.scores) / f"{args.tag}_{split}_rag_strict_a0.0.jsonl")
        print(f"[load {split}] clean={len(clean)} rag={len(rag)}")
        rows = [
            json.loads(l)
            for l in (data / f"contexts_{split}.jsonl").read_text(encoding="utf-8").split("\n")
            if l.strip()
        ]
        out = []
        c = Counter()
        for r in rows:
            qid = int(r["query_id"])
            if qid not in clean or qid not in rag:
                c["missing_score"] += 1
                continue
            l0 = is_correct(clean[qid], args.f1_thresh)
            y = is_correct(rag[qid], args.f1_thresh)
            c["n"] += 1
            c["l0"] += int(l0)
            if l0:
                c["l0_and_rag_correct"] += int(y)
            out.append(
                {
                    "query_id": qid,
                    "l0": int(l0),
                    "y": int(y),
                    "f1_clean": clean[qid]["f1"],
                    "f1_rag": rag[qid]["f1"],
                    "pred_clean": clean[qid]["pred"][:120],
                    "pred_rag": rag[qid]["pred"][:120],
                }
            )
        path = data / f"labels_{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n = c["n"]
        pos = c["l0_and_rag_correct"]
        stats[split] = {
            "n": n,
            "l0_pass": c["l0"],
            "l0_rate": round(c["l0"] / max(n, 1), 3),
            "pos_among_l0": pos,
            "pos_rate_among_l0": round(pos / max(c["l0"], 1), 3),
            "missing_score": c["missing_score"],
        }
        f1_clean = [r["f1_clean"] for r in out]
        f1_rag = [r["f1_rag"] for r in out]
        stats[split]["f1_clean_mean"] = round(100 * statistics.mean(f1_clean), 2) if f1_clean else None
        stats[split]["f1_rag_mean"] = round(100 * statistics.mean(f1_rag), 2) if f1_rag else None
        print(split, stats[split])

    (data / "label_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
