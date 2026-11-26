#!/usr/bin/env python
"""20_extract.py — 用 nnsight 批量抽取逐头激活（生成前最后一个 prompt token）

抓 `self_attn.o_proj.input`（形状 (B,T,H*head_dim)），按每行最后一个有效 token gather，
reshape 成 (H, head_dim)。**不是 o_proj.output**：o_proj 已经把各头混在一起，
头级分解只存在于它的输入。

产物：data/acts/<tag>/<split>.npz
  head (N,L,H,hd) fp16 · query_ids · gold_slot · n_tokens · prompt_sha

用法：
  python scripts/20_extract.py --tag llama32_3b_inst --splits val --limit 8 --check   # 冒烟+校验
  python scripts/20_extract.py --tag llama32_3b_inst --batch 8                        # 全量
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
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


def pad_batch(ids_list: list[torch.Tensor], pad_id: int):
    B = len(ids_list)
    T = max(x.shape[-1] for x in ids_list)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    mask = torch.zeros((B, T), dtype=torch.long)
    for b, x in enumerate(ids_list):
        L = x.shape[-1]
        ids[b, :L] = x[0]
        mask[b, :L] = 1
    return ids, mask


def capture_batch(model, ids: torch.Tensor, mask: torch.Tensor, n_layers: int) -> torch.Tensor:
    """返回 (B, L, H*hd)：每行最后一个有效 token 的头激活。"""
    B = ids.shape[0]
    last = mask.sum(dim=1) - 1
    rows = torch.arange(B, device=ids.device)
    outs = []
    with torch.no_grad(), model.trace(input_ids=ids, attention_mask=mask):
        for i in range(n_layers):
            inp = model.model.layers[i].self_attn.o_proj.input  # (B, T, H*hd)
            outs.append(inp[rows, last, :].save())
    return torch.stack([o.float() for o in outs], dim=1).detach().cpu()  # (B, L, H*hd)


def hf_reference(model, ids: torch.Tensor, mask: torch.Tensor, n_layers: int) -> np.ndarray:
    """独立实现：HF forward_pre_hook 抓 o_proj 输入，用于交叉校验。"""
    caps: dict[int, torch.Tensor] = {}
    hs = []
    for i in range(n_layers):
        def make(i):
            def hook(_mod, inp):
                caps[i] = inp[0].detach().float().cpu()
            return hook

        hs.append(model._model.model.layers[i].self_attn.o_proj.register_forward_pre_hook(make(i)))
    try:
        with torch.no_grad():
            model._model.model(input_ids=ids, attention_mask=mask)
    finally:
        for h in hs:
            h.remove()
    last = (mask.sum(dim=1) - 1).cpu()
    rows = torch.arange(ids.shape[0])
    return torch.stack([caps[i][rows, last, :] for i in range(n_layers)], dim=1).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=sorted(MODELS))
    ap.add_argument("--data", default="data")
    ap.add_argument("--splits", default="val,test,train")
    ap.add_argument("--style", default="strict", choices=["strict", "legacy"])
    ap.add_argument("--condition", default="rag", choices=["rag", "clean"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    from nnsight import LanguageModel

    repo_id, kind = MODELS[args.tag]
    dtype = getattr(torch, args.dtype)
    model = LanguageModel(repo_id, device_map="cuda", dtype=dtype)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    dev = torch.device("cuda")
    cfg = model._model.config
    n_layers, n_heads = cfg.num_hidden_layers, cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // n_heads
    pad_id = model.tokenizer.pad_token_id or model.tokenizer.eos_token_id
    print(f"[load] {args.tag} L={n_layers} H={n_heads} hd={head_dim} pad={pad_id}", flush=True)

    data = Path(args.data)
    out_dir = data / "acts" / (args.tag if args.condition == "rag" else f"{args.tag}_clean")
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits.split(","):
        split = split.strip()
        rows = load_rows(data, split)
        if args.limit:
            rows = rows[: args.limit]
        n = len(rows)
        t0 = time.time()
        if args.condition == "clean":  # 只给金标段，用于估计"噪声方向"
            texts = [
                build_prompt(r["query"], [p for p in r["passages"] if p["is_selected"] == 1], style=args.style)
                for r in rows
            ]
        else:
            texts = [build_prompt(r["query"], r["passages"], style=args.style) for r in rows]
        ids_list = [encode(model.tokenizer, t, kind, device="cpu") for t in texts]
        order = sorted(range(n), key=lambda i: ids_list[i].shape[-1])  # 按长度分桶，减少 padding

        head = np.zeros((n, n_layers, n_heads, head_dim), dtype=np.float16)
        done = 0
        t1 = time.time()
        for s in range(0, n, args.batch):
            chunk = order[s : s + args.batch]
            ids, mask = pad_batch([ids_list[i] for i in chunk], pad_id)
            ids, mask = ids.to(dev), mask.to(dev)
            out = capture_batch(model, ids, mask, n_layers)  # (B, L, H*hd)
            for b, i in enumerate(chunk):
                head[i] = out[b].numpy().reshape(n_layers, n_heads, head_dim).astype(np.float16)
            if args.check and s == 0:
                ref = hf_reference(model, ids, mask, n_layers)
                print(f"  [check] batch0 max|Δ| vs HF hook = {np.abs(out.numpy() - ref).max():.3e}", flush=True)
            done += len(chunk)
            if done % (args.batch * 10) == 0 or done == n:
                el = time.time() - t1
                print(f"  [{split}] {done}/{n} {el:.0f}s ({el/done*1000:.0f} ms/row)", flush=True)

        qids = np.array([r["query_id"] for r in rows], dtype=np.int64)
        slots = np.array([r["gold_slot"] for r in rows], dtype=np.int8)
        ntok = np.array([ids_list[i].shape[-1] for i in range(n)], dtype=np.int32)
        shas = np.array([zlib.crc32(t.encode()) & 0xFFFFFFFF for t in texts], dtype=np.uint32)
        path = out_dir / f"{split}.npz"
        np.savez(path, head=head, query_ids=qids, gold_slot=slots, n_tokens=ntok, prompt_sha=shas)
        el = time.time() - t0
        print(f"[save] {path} n={n} {el:.0f}s ({el/max(n,1)*1000:.0f} ms/row)", flush=True)


if __name__ == "__main__":
    main()
