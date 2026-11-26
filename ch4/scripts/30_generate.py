#!/usr/bin/env python
"""30_generate.py — 批量生成（基线 / RAG / CoT / 头级干预）

为什么用 HF hook 而不是 nnsight 批量跑：nnsight 每个 trace 有 ~0.7s 固定开销，
6 万次生成会变成几十小时；干预本身只是"对 o_proj 输入的最后一行加一个向量"，
用 forward_pre_hook 等价实现，并且已用 nnsight 在同样编辑下做过逐位一致性校验
（scripts/20_extract.py --check、docs/ 里的校验记录）。

产物：results/gen/<run>.jsonl
  {"query_id", "pred", "raw", "n_new_tokens", "sec"}
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from prompting import build_prompt, encode

MODELS = {
    "llama32_3b_inst": ("meta-llama/Llama-3.2-3B-Instruct", "instruct"),
    "llama32_3b": ("meta-llama/Llama-3.2-3B", "base"),
    "llama31_8b_inst": ("meta-llama/Llama-3.1-8B-Instruct", "instruct"),
    "llama31_8b": ("meta-llama/Llama-3.1-8B", "base"),
    "mistral_7b_inst": ("mistralai/Mistral-7B-Instruct-v0.3", "instruct"),
    "mistral_7b": ("mistralai/Mistral-7B-v0.3", "base"),
    "qwen25_7b_inst": ("Qwen/Qwen2.5-7B-Instruct", "instruct"),
    "qwen25_7b": ("Qwen/Qwen2.5-7B", "base"),
}


def load_rows(data: Path, split: str) -> list[dict]:
    rows = []
    for line in (data / f"contexts_{split}.jsonl").read_text(encoding="utf-8").split("\n"):
        if line.strip():
            rows.append(json.loads(line))
    return rows


def clean_pred(text: str) -> str:
    """取第一行/第一句，去掉句末标点与引号。"""
    t = text.strip().split("\n")[0].strip()
    for sep in [". ", "? ", "! "]:
        if sep in t:
            t = t.split(sep)[0]
    t = t.strip().strip("\"'`* ")
    return t.rstrip(".,;:!?").strip()


def left_pad(ids_list, pad_id):
    B = len(ids_list)
    T = max(x.shape[-1] for x in ids_list)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    mask = torch.zeros((B, T), dtype=torch.long)
    for b, x in enumerate(ids_list):
        L = x.shape[-1]
        ids[b, T - L :] = x[0]
        mask[b, T - L :] = 1
    return ids, mask


def make_hook(heads, alpha, mode="step"):
    """heads: list of (layer, head, dir_vec(np), sigma)。按层分组，pre_forward_hook 改最后一行。"""
    by_layer: dict[int, list] = {}
    for layer, head, vec, sigma in heads:
        by_layer.setdefault(layer, []).append((head, vec, sigma))
    def hook_factory(layer_idx):
        groups = by_layer[layer_idx]

        def hook(_module, args):
            # prefill 模式：只有第一次前向（T>1）编辑；步进时 T==1（有 KV cache）不编辑
            if mode == "prefill" and args[0].shape[1] == 1:
                return None
            x = args[0]  # (B, T, H*hd)
            if x.shape[1] == 0:
                return None
            for head, vec, sigma in groups:
                d = torch.as_tensor(vec, dtype=x.dtype, device=x.device)
                x[:, -1, head * d.numel() : (head + 1) * d.numel()] += alpha * sigma * d
            return None

        return hook

    return hook_factory


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=sorted(MODELS))
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="val")
    ap.add_argument("--style", default="strict", choices=["strict", "legacy", "cot", "naive"])
    ap.add_argument("--condition", default="rag", choices=["naive", "rag", "clean", "cot", "edit"])
    ap.add_argument("--heads", default=None, help="edit 条件的 heads json")
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--edit-mode", default="step", choices=["step", "prefill"])
    ap.add_argument("--target-norm", type=float, default=0.0,
                    help=">0 时忽略 --alpha，按 sum(sigma) 反推 alpha，使总注入范数 = 该值")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--out", default="results/gen")
    ap.add_argument("--tag-out", default="")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo_id, kind = MODELS[args.tag]
    dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(repo_id)
    model = AutoModelForCausalLM.from_pretrained(repo_id, dtype=dtype, device_map="cuda").eval()
    pad_id = tok.pad_token_id or tok.eos_token_id
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    print(f"[load] {args.tag} {repo_id}", flush=True)

    heads = []
    if args.condition == "edit":
        blob = json.loads(Path(args.heads).read_text())
        for l, h in blob["heads"]:
            key = f"{l},{h}"
            heads.append((l, h, np.array(blob["dirs"][key], dtype=np.float32), float(blob["sigmas"][key])))
        if args.target_norm > 0:
            total = sum(h[3] for h in heads)
            args.alpha = args.target_norm / max(total, 1e-9)
            print(f"[edit] norm-matched: total_sigma={total:.2f} -> alpha={args.alpha:.3f} (target {args.target_norm})", flush=True)
        print(f"[edit] K={len(heads)} alpha={args.alpha} mode={args.edit_mode}", flush=True)

    rows = load_rows(Path(args.data), args.split)
    if args.limit:
        rows = rows[: args.limit]
    n = len(rows)
    style = "naive" if args.condition == "naive" else ("cot" if args.condition == "cot" else args.style)
    texts = []
    for r in rows:
        if args.condition == "naive":
            ps = None
        elif args.condition == "clean":
            ps = [p for p in r["passages"] if p["is_selected"] == 1]  # L0：只给金标段
        else:
            ps = r["passages"]
        # legacy/strict 模板里保留 Passage-k 编号，位置信息由数据本身控制
        texts.append(build_prompt(r["query"], ps, style=style))
    ids_list = [encode(tok, t, kind, device="cpu") for t in texts]

    handles = []
    if args.condition == "edit":
        hook_factory = make_hook(heads, args.alpha, mode=args.edit_mode)
        for layer in {l for l, *_ in heads}:
            mod = model.model.layers[layer].self_attn.o_proj
            handles.append(mod.register_forward_pre_hook(hook_factory(layer)))
    out_path = Path(args.out) / f"{args.tag_out or args.tag}_{args.split}_{args.condition}_{style}_a{args.alpha}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    n_tok = 0
    with out_path.open("w", encoding="utf-8") as f, torch.no_grad():
        for s in range(0, n, args.batch):
            chunk = list(range(s, min(s + args.batch, n)))
            ids, mask = left_pad([ids_list[i] for i in chunk], pad_id)
            ids, mask = ids.cuda(), mask.cuda()
            gen = model.generate(
                input_ids=ids,
                attention_mask=mask,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                num_return_sequences=1,
                pad_token_id=pad_id,
            )
            new = gen[:, ids.shape[1] :]
            for b, i in enumerate(chunk):
                toks = new[b]
                keep = int((toks != pad_id).sum())
                raw = tok.decode(toks[:keep], skip_special_tokens=True)
                f.write(
                    json.dumps(
                        {
                            "query_id": rows[i]["query_id"],
                            "pred": clean_pred(raw),
                            "raw": raw,
                            "n_new_tokens": keep,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                n_tok += keep
            done = len(chunk) + s
            if done % (args.batch * 10) == 0 or done == n:
                el = time.time() - t0
                print(f"  {done}/{n} {el:.0f}s ({el/done*1000:.0f} ms/row, {n_tok/el:.0f} tok/s)", flush=True)

    for h in handles:
        h.remove()
    print(f"[done] {out_path} n={n} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
