#!/usr/bin/env bash
# E0b: base 模型可答性体检（干净上下文 60 条，F1 >= 0.20 才继续）
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1
for TAG in llama32_3b llama31_8b mistral_7b qwen25_7b; do
  echo "== $TAG"
  python scripts/30_generate.py --tag $TAG --split val --condition clean --style strict \
      --limit 60 --batch 10 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
  python scripts/31_score.py --pred results/gen/${TAG}_val_clean_strict_a0.0.jsonl | head -1
done
