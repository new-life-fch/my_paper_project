#!/usr/bin/env python
"""verify_new_cache.py — 新第三章缓存的身份验证（是否为 o_proj 输入）

对某模型 val 第 0 行：重跑一次前向，抓每层 o_proj 的 input/output，
比较缓存张量与两者，并用 W 的列块重建 o_proj 输出。
"""
import argparse, importlib.util, sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = "/root/autodl-tmp/my_paper_project/ch3"
sys.path.insert(0, ROOT)

MODELS = {
    "llama32_3b": "meta-llama/Llama-3.2-3B",
    "llama31_8b": "meta-llama/Llama-3.1-8B",
    "mistral_7b": "mistralai/Mistral-7B-v0.3",
    "qwen25_7b": "Qwen/Qwen2.5-7B",
    "llama32_3b_instruct": "meta-llama/Llama-3.2-3B-Instruct",
    "llama31_8b_instruct": "meta-llama/Llama-3.1-8B-Instruct",
    "mistral_7b_instruct": "mistralai/Mistral-7B-Instruct-v0.3",
    "qwen25_7b_instruct": "Qwen/Qwen2.5-7B-Instruct",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="llama32_3b")
    ap.add_argument("--layers", default="0,10,20,27")
    ap.add_argument("--cache", default=None)
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("ei", f"{ROOT}/scripts/extract_instruct.py")
    ei = importlib.util.module_from_spec(spec); spec.loader.exec_module(ei)
    from src.data import load_ms_marco, split_by_query

    cache = Path(args.cache or f"{ROOT}/results/cache/{args.tag}_q1500_instruct")
    d = torch.load(cache / "attn_val.pt", map_location="cpu", weights_only=False)
    acts, qid0 = d["acts"], int(d["query_ids"][0])
    print(f"[{args.tag}] cache acts {tuple(acts.shape)} {acts.dtype} qid0={qid0}")

    samples = load_ms_marco(n_queries=1500, max_passages_per_query=5, seed=42)
    _, val_s, _ = split_by_query(samples, seed=42)
    s0 = next(s for s in val_s if int(s["query_id"]) == qid0)
    prompt = ei.build_instruct_prompt(s0["query"], s0["passage"], "canonical")

    repo = MODELS[args.tag]
    tok = AutoTokenizer.from_pretrained(repo)
    m = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float16, device_map="cuda").eval()
    ids = tok(prompt, return_tensors="pt").input_ids.cuda()

    cap = {}
    hs = []
    for l in range(m.config.num_hidden_layers):
        def make(l):
            def hook(_mod, inp, out):
                cap[l] = (inp[0][0, -1, :].detach().float().cpu(), out[0, -1, :].detach().float().cpu())
            return hook
        hs.append(m.model.layers[l].self_attn.o_proj.register_forward_hook(make(l)))
    with torch.no_grad():
        m(input_ids=ids)
    for h in hs:
        h.remove()

    H = m.config.num_attention_heads
    HD = m.config.hidden_size // H
    L = m.config.num_hidden_layers
    for l in [int(x) for x in args.layers.split(",")]:
        if l >= L:
            continue
        z = acts[0, l * H:(l + 1) * H, :].float()
        ref_in, ref_out = cap[l]
        W = m.model.layers[l].self_attn.o_proj.weight.detach().float().cpu()
        b = m.model.layers[l].self_attn.o_proj.bias
        b = None if b is None else b.detach().float().cpu()
        recon = sum(z[h] @ W[:, h * HD:(h + 1) * HD].t() for h in range(H))
        if b is not None:
            recon = recon + b
        zo = ref_out.view(H, HD)
        recon_o = sum(zo[h] @ W[:, h * HD:(h + 1) * HD].t() for h in range(H))
        if b is not None:
            recon_o = recon_o + b
        print(f"  L{l}: max|z-in|={(z-ref_in.view(H,HD)).abs().max():.3e} "
              f"max|z-out|={(z-ref_out.view(H,HD)).abs().max():.3e} "
              f"rel(recon_z)={((recon-ref_out).norm()/ref_out.norm()):.3e} "
              f"rel(recon_out)={((recon_o-ref_out).norm()/ref_out.norm()):.3e}")


if __name__ == "__main__":
    main()
