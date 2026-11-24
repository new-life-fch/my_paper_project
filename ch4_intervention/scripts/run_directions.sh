#!/usr/bin/env bash
# run_directions.sh TAG [K] — 方向对比赛：w 方向、噪声方向（各含随机对照）
set -euo pipefail
TAG=${1:?usage: run_directions.sh TAG [K]}
K=${2:-32}
cd "$(dirname "$0")/.."
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1

echo "== extract clean acts"
python scripts/20_extract.py --tag "$TAG" --condition clean --splits train,val --batch 16 2>&1 | grep -v "Loading weights" | tail -2

echo "== build directions"
python scripts/45_directions.py --tag "$TAG" --k "$K" --also-random 2>&1 | tail -6

for DIR in wdir noisedir; do
  for A in 2 4 7; do
    echo "== $DIR alpha=$A"
    python scripts/30_generate.py --tag "$TAG" --split val --condition edit --style strict \
        --heads "results/probes/${TAG}_k${K}_${DIR}.json" --alpha "$A" --batch 12 \
        --tag-out "${TAG}_${DIR}" 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
    python scripts/31_score.py --pred "results/gen/${TAG}_${DIR}_val_edit_strict_a${A}.jsonl" | head -1
  done
  echo "== $DIR random control alpha=4"
  python scripts/30_generate.py --tag "$TAG" --split val --condition edit --style strict \
      --heads "results/probes/${TAG}_k${K}_${DIR}_rand.json" --alpha 4 --batch 12 \
      --tag-out "${TAG}_${DIR}_rand" 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
  python scripts/31_score.py --pred "results/gen/${TAG}_${DIR}_rand_val_edit_strict_a4.0.jsonl" | head -1
done
