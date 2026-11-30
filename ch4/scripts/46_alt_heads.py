#!/usr/bin/env python
"""46_alt_heads.py — 用"别的头集合"重建 com 方向头文件（E7 衔接 C / 选头消融）

支持三种来源：
  ch3   第三章按相关性 AUC 选的 top-k（读 results/bridge_b.json）
  ch4   第四章按依从性 AUC 选的 top-k（读 results/probes/<tag>.json 的 ranking）
  rand  同一模型上随机抽 k 个头

方向和 σ 一律在**这批头**上用训练集激活重新估计（com 质心差 / 投影标准差），
保证与主实验同口径。

用法：python scripts/46_alt_heads.py --tag qwen25_7b_inst --source ch3 --k 20
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_labels(path: Path) -> dict[int, dict]:
    out = {}
    for line in path.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            r = json.loads(line)
            out[int(r["query_id"])] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--source", required=True,
                    choices=["ch3", "ch4", "rand", "bottom", "randearly"])
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--early-layers", type=int, default=7, help="randearly 的层范围 [0, early_layers)")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--data", default="data")
    ap.add_argument("--probes", default="results/probes")
    ap.add_argument("--bridge", default="results/bridge_b.json")
    args = ap.parse_args()

    if args.source == "ch3":
        b = json.loads(Path(args.bridge).read_text())[args.tag]
        heads = [tuple(x) for x in b["ch3_top20"][: args.k]]
    elif args.source == "ch4":
        p = json.loads((Path(args.probes) / f"{args.tag}.json").read_text())
        heads = [(l, h) for l, h, _ in p["ranking"][: args.k]]
    elif args.source == "bottom":
        p = json.loads((Path(args.probes) / f"{args.tag}.json").read_text())
        heads = [(l, h) for l, h, _ in p["ranking"][-args.k:]]
    elif args.source == "randearly":
        p = json.loads((Path(args.probes) / f"{args.tag}.json").read_text())
        L = len(p["auc_matrix"]); H = len(p["auc_matrix"][0])
        cand = [(l, h) for l in range(min(args.early_layers, L)) for h in range(H)]
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(cand), size=args.k, replace=False)
        heads = [cand[i] for i in idx]
    else:
        p = json.loads((Path(args.probes) / f"{args.tag}.json").read_text())
        L = len(p["auc_matrix"])
        H = len(p["auc_matrix"][0])
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(L * H, size=args.k, replace=False)
        heads = [(int(i // H), int(i % H)) for i in idx]

    data = Path(args.data)
    lab = load_labels(data / "labels_train.jsonl")
    z = np.load(data / "acts" / args.tag / "train.npz")
    id2row = {int(q): i for i, q in enumerate(z["query_ids"])}
    idx = [id2row[q] for q in lab if q in id2row]
    y = np.array([lab[q]["y"] for q in lab if q in id2row])

    dirs, sigmas = {}, {}
    for l, h in heads:
        x = z["head"][idx, l, h, :].astype(np.float32)
        v = x[y == 1].mean(0) - x[y == 0].mean(0)
        v /= np.linalg.norm(v) + 1e-8
        dirs[f"{l},{h}"] = v.round(5).tolist()
        sigmas[f"{l},{h}"] = float(np.std(x @ v))

    out = {
        "tag": args.tag,
        "K": len(heads),
        "seed": args.seed if args.source in ("rand", "randearly") else None,
        "source": args.source,
        "heads": [list(h) for h in heads],
        "dirs": dirs,
        "sigmas": sigmas,
    }
    path = Path(args.probes) / f"{args.tag}_k{args.k}_{args.source}.json"
    path.write_text(json.dumps(out))
    depths = [l / (len(json.loads((Path(args.probes) / f'{args.tag}.json').read_text())['auc_matrix']) - 1) for l, _ in heads]
    print(f"[save] {path} K={len(heads)} mean_depth={np.mean(depths):.2f}")


if __name__ == "__main__":
    main()
