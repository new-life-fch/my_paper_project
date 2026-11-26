#!/usr/bin/env bash
# E3 噪声扫描：Qwen，n ∈ {1,2,3,5,9} 段，基线 vs 干预
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1
TAG=qwen25_7b_inst
for N in 1 2 3 5 9; do
  echo "== n=$N baseline"
  python scripts/30_generate.py --tag $TAG --split sweep_n$N --condition rag --style strict --batch 12 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
  python scripts/31_score.py --pred results/gen/${TAG}_sweep_n${N}_rag_strict_a0.0.jsonl | head -1
  echo "== n=$N edit"
  python scripts/30_generate.py --tag $TAG --split sweep_n$N --condition edit --style strict \
     --heads results/probes/${TAG}_k32_heads.json --alpha 4 --batch 12 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
  python scripts/31_score.py --pred results/gen/${TAG}_sweep_n${N}_edit_strict_a4.0.jsonl | head -1
done
echo "######## E3 DONE"
