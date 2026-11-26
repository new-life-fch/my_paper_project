#!/usr/bin/env bash
# 对 4 个 instruct 模型跑方向对比赛：w 方向 / 噪声方向（各带随机对照）
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1
K=32
for TAG in llama32_3b_inst llama31_8b_inst qwen25_7b_inst mistral_7b_inst; do
  echo "######## $TAG"
  python scripts/20_extract.py --tag $TAG --condition clean --splits train,val --batch 16 2>&1 | grep -v "Loading weights" | tail -1
  python scripts/45_directions.py --tag $TAG --k $K --also-random 2>&1 | grep -E "save|rows" | tail -4
  for DIR in wdir noisedir; do
    for A in 2 4; do
      python scripts/30_generate.py --tag $TAG --split val --condition edit --style strict \
          --heads results/probes/${TAG}_k${K}_${DIR}.json --alpha $A --batch 12 \
          --tag-out ${TAG}_${DIR} 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
      python scripts/31_score.py --pred results/gen/${TAG}_${DIR}_val_edit_strict_a${A}.0.jsonl | head -1
    done
    python scripts/30_generate.py --tag $TAG --split val --condition edit --style strict \
        --heads results/probes/${TAG}_k${K}_${DIR}_rand.json --alpha 4 --batch 12 \
        --tag-out ${TAG}_${DIR}_rand 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
    python scripts/31_score.py --pred results/gen/${TAG}_${DIR}_rand_val_edit_strict_a4.0.jsonl | head -1
  done
done
