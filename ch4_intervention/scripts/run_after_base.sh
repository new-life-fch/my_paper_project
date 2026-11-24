#!/usr/bin/env bash
# 等 base 链跑完（标记文件 + GPU 空闲）后：E7 选头消融（Qwen）+ 8B 测试集确认
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1
MARK=results/gen/qwen25_7b_randdir_val_edit_strict_a4.0.jsonl

for i in $(seq 1 420); do   # 最多 7 小时
  if [ -f "$MARK" ] && [ "$(wc -l < "$MARK")" -ge 700 ]; then
    if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
      echo "[after-base] GPU idle, starting"; break
    fi
  fi
  sleep 60
done

echo "######## E7: head-set ablation on qwen (k=20)"
for SRC in ch3 ch4 rand; do
  python scripts/30_generate.py --tag qwen25_7b_inst --split val --condition edit --style strict \
    --heads results/probes/qwen25_7b_inst_k20_${SRC}.json --alpha 4 --batch 12 \
    --tag-out qwen25_7b_inst_k20${SRC} 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
  python scripts/31_score.py --pred results/gen/qwen25_7b_inst_k20${SRC}_val_edit_strict_a4.0.jsonl | head -1
done

echo "######## 8B test confirmation"
for COND in rag edit; do
  python scripts/30_generate.py --tag llama31_8b_inst --split test --condition $COND --style strict \
    --heads results/probes/llama31_8b_inst_k32_heads.json --alpha 4 --batch 12 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
done
python scripts/31_score.py --pred results/gen/llama31_8b_inst_test_rag_strict_a4.0.jsonl | head -1
python scripts/31_score.py --pred results/gen/llama31_8b_inst_test_edit_strict_a4.0.jsonl | head -1
echo "######## AFTER-BASE DONE"
