#!/usr/bin/env bash
# run_phase1.sh TAG — 一个模型的第一阶段完整流水线
#   生成(rag/clean) -> 打分 -> 三层标签 -> 抽取激活 -> 逐头探针
# 用法: bash scripts/run_phase1.sh qwen25_7b_inst
set -euo pipefail
TAG=${1:?usage: run_phase1.sh TAG}
cd "$(dirname "$0")/.."
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1

for SPLIT in val train; do
  for COND in rag clean; do
    echo "== gen $TAG $SPLIT $COND"
    python scripts/30_generate.py --tag "$TAG" --split "$SPLIT" --condition "$COND" \
        --style strict --batch 12 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
  done
done

for SPLIT in val train; do
  for COND in rag clean; do
    python scripts/31_score.py --pred "results/gen/${TAG}_${SPLIT}_${COND}_strict_a0.0.jsonl" | head -1
  done
done

python scripts/32_labels.py --tag "$TAG" --splits val,train

echo "== extract $TAG"
python scripts/20_extract.py --tag "$TAG" --splits train,val --batch 16 2>&1 | grep -v "Loading weights" | tail -3

echo "== probe $TAG"
python scripts/40_probe.py --tag "$TAG" 2>&1 | grep -E "data|combined|save" | tail -8
