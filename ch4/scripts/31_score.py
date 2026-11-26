#!/usr/bin/env python
"""31_score.py — 用规范化答案给生成结果打分（EM / F1），并落到逐条记录

匹配口径（PLAN.md §3.5）：
  * 归一化：小写、去标点、去冠词、压空格；
  * 正确（correct = EM）：预测等于 short_answer 或任一 alias，或预测**包含**该答案短语；
  * F1：token 级 F1，取 short_answer 与各 alias 中的最大值。

产物：results/score/<run>.jsonl + 汇总打印
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ART = {"a", "an", "the"}


def norm(text: str) -> str:
    t = text.lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    toks = [w for w in t.split() if w not in ART]
    return " ".join(toks)


def token_f1(pred: str, gold: str) -> float:
    p, g = pred.split(), gold.split()
    if not p or not g:
        return 0.0
    common = 0
    gp = list(g)
    for w in p:
        if w in gp:
            gp.remove(w)
            common += 1
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def load_answers(path: Path) -> dict[int, dict]:
    out = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("invalid"):
            continue
        out[int(r["query_id"])] = r
    return out


def score_one(pred_raw: str, ans: dict) -> dict:
    pred = norm(pred_raw)
    forms = [ans.get("short_answer", "")] + list(ans.get("aliases") or [])
    forms = [norm(f) for f in forms if f and norm(f)]
    if not pred or not forms:
        return {"em": 0, "f1": 0.0, "contains": False, "correct": False}
    best_f1, best_form = 0.0, ""
    for f in forms:
        f1 = token_f1(pred, f)
        if f1 > best_f1:
            best_f1, best_form = f1, f
    # EM 严格；correct 允许"答案短语被裹在句子里"（用于标签，不用于指标）
    em = int(pred in forms)
    contains = contains_phrase(pred, forms)
    correct = bool(em) or best_f1 >= 0.75 or contains
    return {"em": em, "f1": best_f1, "contains": contains, "correct": correct}


def contains_phrase(pred: str, forms: list[str]) -> bool:
    pad = f" {pred} "
    return any(f" {f} " in pad for f in forms if f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", default="data/answers.jsonl")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", default="results/score")
    args = ap.parse_args()

    ans = load_answers(Path(args.answers))
    pred_path = Path(args.pred)
    out_path = Path(args.out) / pred_path.name
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = skipped = 0
    em_sum = f1_sum = corr_sum = 0.0
    rows_out = []
    for line in pred_path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        r = json.loads(line)
        qid = int(r["query_id"])
        a = ans.get(qid)
        if (not a) or a.get("answerable") is not True:
            skipped += 1
            continue
        sc = score_one(r["pred"], a)
        n += 1
        em_sum += sc["em"]
        f1_sum += sc["f1"]
        corr_sum += sc["correct"]
        rows_out.append(
            {
                "query_id": qid,
                "pred": r["pred"],
                "gold": a["short_answer"],
                "em": sc["em"],
                "f1": round(sc["f1"], 4),
                "correct": int(sc["correct"]),
            }
        )

    with out_path.open("w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"{pred_path.name}: n={n} skipped={skipped} EM={100*em_sum/max(n,1):.2f} "
        f"F1={100*f1_sum/max(n,1):.2f} correct={100*corr_sum/max(n,1):.2f}"
    )
    print(f"[save] {out_path}")


if __name__ == "__main__":
    main()
