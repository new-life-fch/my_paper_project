#!/usr/bin/env bash
# E7 范数匹配版：三个头集合在同一"总注入范数"下比较
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1
TAG=qwen25_7b_inst
for NORM in 71.5 136.0; do
  for SRC in ch3 ch4 rand; do
    echo "== $SRC norm=$NORM"
    python scripts/30_generate.py --tag $TAG --split val --condition edit --style strict \
      --heads results/probes/${TAG}_k20_${SRC}.json --target-norm $NORM --alpha 4 --batch 12 \
      --tag-out ${TAG}_k20${SRC}_nm${NORM} 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
    python scripts/31_score.py --pred results/gen/${TAG}_k20${SRC}_nm${NORM}_val_edit_strict_a4.0.jsonl | head -1
  done
done
echo "######## E7NORM DONE"
