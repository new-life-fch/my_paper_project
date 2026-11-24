#!/usr/bin/env python
"""11_canonicalize.py — 用 DeepSeek 把 MS MARCO 的自由文本答案压成短答案 + 别名

每 query 只调用一次（见 PLAN.md §3.3），结果追加进 data/answers.jsonl，可断点续跑。
之后所有"答对/答错"判定都用这里的 short_answer/aliases 做字符串匹配，不再调 API。

用法：
  python scripts/11_canonicalize.py --limit 8            # 冒烟
  python scripts/11_canonicalize.py --workers 8          # 全量（约 8.6k 次）
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

API_URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"

SYSTEM = "You extract short, checkable answers. Reply with JSON only."

PROMPT = """Question:
{query}

Evidence passage (the only passage known to be relevant):
{passage}

Reference answer written by a human annotator:
{reference}

Task: reduce the reference answer to the minimal answer span for this question.

Return a JSON object with exactly these keys:
{{"short_answer": "...", "aliases": ["..."], "answerable": true, "evidence_span": "..."}}

Rules:
- "short_answer": 1-4 words (an entity, number, date or short phrase). It must occur verbatim in the reference answer or in the evidence passage.
- "aliases": 0-5 alternative surface forms that a correct answer could legitimately use (abbreviations, full forms, synonyms). Same character case as they would appear naturally.
- "answerable": true only if the evidence passage supports answering the question. Set false and use "" for short_answer when the reference answer does not actually answer the question, OR when the question asks for a definition/explanation and the minimal faithful answer would be longer than 4 words (such items cannot be scored by exact match).
- "evidence_span": a contiguous substring copied verbatim from the evidence passage that contains the answer, at most 40 words.
- No explanations. JSON only."""


def load_key(path: str) -> str:
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"DEEPSEEK_API_KEY\s*[=:]\s*(\S+)", line)
        if m:
            return m.group(1)
    raise SystemExit("DEEPSEEK_API_KEY not found in key file")


def call_api(key: str, prompt: str, timeout: int = 90) -> dict:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0,
        "max_tokens": 900,  # deepseek-flash 会先花掉 reasoning token
        "response_format": {"type": "json_object"},
        "stream": False,
    }
    for attempt in range(4):
        try:
            r = requests.post(
                API_URL,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=payload,
                timeout=timeout,
            )
            if r.status_code == 200:
                d = r.json()
                content = d["choices"][0]["message"]["content"]
                try:
                    parsed = json.loads(content)
                except json.JSONDecodeError:
                    m = re.search(r"\{.*\}", content, re.S)
                    if not m:
                        return {"ok": False, "error": "unparsable content"}
                    parsed = json.loads(m.group(0))
                return {"ok": True, "data": parsed, "usage": d.get("usage", {})}
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 * (attempt + 1))
                continue
            return {"ok": False, "error": f"HTTP {r.status_code}: {r.text[:200]}"}
        except Exception as e:  # noqa: BLE001
            time.sleep(2 * (attempt + 1))
            last = str(e)
    return {"ok": False, "error": locals().get("last", "retries exhausted")}


def valid(rec: dict) -> tuple[bool, str]:
    if not isinstance(rec, dict):
        return False, "not a dict"
    sa = rec.get("short_answer", "")
    if not isinstance(sa, str):
        return False, "short_answer not str"
    if rec.get("answerable") is False:
        return True, "unanswerable"
    if not sa.strip():
        return False, "empty short_answer"
    if len(sa.split()) > 5:
        # 定义题：压不成短答案，直接当不可答丢掉（不进重试队列）
        rec["answerable"] = False
        rec["short_answer"] = ""
        rec["_reason"] = "too_long"
        return True, "too_long"
    if not isinstance(rec.get("aliases", []), list):
        return False, "aliases not list"
    return True, "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--key-file", default="api-key.txt")
    ap.add_argument("--splits", default="test,val,train")
    ap.add_argument("--limit", type=int, default=0, help="本次最多调用多少条（0=全部）")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--retry-invalid", action="store_true", help="重跑之前校验失败的条目")
    args = ap.parse_args()

    data = Path(args.data)
    key = load_key(args.key_file)
    out_path = data / "answers.jsonl"

    done = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").split("\n"):
            try:
                r = json.loads(line)
                done[int(r["query_id"])] = r
            except Exception:  # noqa: BLE001
                continue
    print(f"[resume] already done: {len(done)}", flush=True)

    jobs = []
    for split in args.splits.split(","):
        split = split.strip()
        path = data / f"contexts_{split}.jsonl"
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            rec = json.loads(line)
            qid = int(rec["query_id"])
            if qid in done:
                if not (args.retry_invalid and done[qid].get("invalid")):
                    continue
            gold = next(p["text"] for p in rec["passages"] if p["is_selected"] == 1)
            jobs.append((split, qid, rec["query"], gold, rec["answers"][0]))
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"[plan] to call: {len(jobs)} (workers={args.workers})", flush=True)
    if not jobs:
        return

    lock = threading.Lock()
    fh = out_path.open("a", encoding="utf-8")
    n_ok = n_bad = n_unans = 0
    tokens_in = tokens_out = 0
    t0 = time.time()

    def work(job):
        split, qid, query, gold, ref = job
        prompt = PROMPT.format(query=query, passage=gold[:1800], reference=ref[:600])
        return job, call_api(key, prompt)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(work, j) for j in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            (split, qid, query, gold, ref), res = fut.result()
            with lock:
                if res["ok"]:
                    rec = res["data"]
                    ok, why = valid(rec)
                    if ok:
                        n_ok += 1
                        if rec.get("answerable") is False:
                            n_unans += 1
                    else:
                        n_bad += 1
                        rec = {"short_answer": "", "aliases": [], "answerable": None, "error": why}
                    usage = res.get("usage", {})
                    tokens_in += int(usage.get("prompt_tokens", 0))
                    tokens_out += int(usage.get("completion_tokens", 0))
                    row = {
                        "invalid": (not ok),
                        "query_id": qid,
                        "split": split,
                        "short_answer": rec.get("short_answer", ""),
                        "aliases": rec.get("aliases", [])[:5],
                        "answerable": rec.get("answerable"),
                        "reason": rec.get("_reason", ""),
                        "evidence_span": (rec.get("evidence_span") or "")[:300],
                        "model": MODEL,
                    }
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                else:
                    n_bad += 1
                    fh.write(
                        json.dumps(
                            {"query_id": qid, "split": split, "error": res.get("error", "unknown")},
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    fh.flush()
            if i % 50 == 0 or i == len(jobs):
                el = time.time() - t0
                print(
                    f"[{i}/{len(jobs)}] ok={n_ok} unans={n_unans} bad={n_bad} "
                    f"tok_in={tokens_in} tok_out={tokens_out} {el:.0f}s",
                    flush=True,
                )

    fh.close()
    print(f"[done] ok={n_ok} unanswerable={n_unans} bad={n_bad} tokens={tokens_in}+{tokens_out}", flush=True)


if __name__ == "__main__":
    main()
