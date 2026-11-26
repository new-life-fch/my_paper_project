#!/usr/bin/env bash
# 8B 的 val 干预 + 随机对照；Qwen 的 legacy 提示消融
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1

TAG=llama31_8b_inst
python - <<'PY'
import json, numpy as np
b=json.load(open('results/probes/llama31_8b_inst_k32_heads.json'))
rng=np.random.default_rng(2025); dirs={}
for k in b['dirs']:
    v=rng.normal(size=128); v=v/np.linalg.norm(v); dirs[k]=v.round(5).tolist()
json.dump({'tag':b['tag'],'K':b['K'],'heads':b['heads'],'dirs':dirs,'sigmas':b['sigmas']},
          open('results/probes/llama31_8b_inst_k32_randdir.json','w'))
print('randdir written')
PY

for A in 2 4; do
  echo "== 8B edit alpha=$A"
  python scripts/30_generate.py --tag $TAG --split val --condition edit --style strict \
     --heads results/probes/${TAG}_k32_heads.json --alpha $A --batch 12 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
  python scripts/31_score.py --pred results/gen/${TAG}_val_edit_strict_a${A}.0.jsonl | head -1
done
echo "== 8B random alpha=4"
python scripts/30_generate.py --tag $TAG --split val --condition edit --style strict \
   --heads results/probes/${TAG}_k32_randdir.json --alpha 4 --batch 12 --tag-out ${TAG}_randdir 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
python scripts/31_score.py --pred results/gen/${TAG}_randdir_val_edit_strict_a4.0.jsonl | head -1

echo "== Qwen legacy prompt: baseline + edit"
for COND in rag edit; do
  if [ "$COND" = "rag" ]; then OUT=qwen25_7b_inst_val_rag_legacy_a0.0.jsonl; else OUT=qwen25_7b_inst_val_edit_legacy_a4.0.jsonl; fi
  python scripts/30_generate.py --tag qwen25_7b_inst --split val --condition $COND --style legacy \
     --heads results/probes/qwen25_7b_inst_k32_heads.json --alpha 4 --batch 12 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
done
python scripts/31_score.py --pred results/gen/qwen25_7b_inst_val_rag_legacy_a0.0.jsonl | head -1
python scripts/31_score.py --pred results/gen/qwen25_7b_inst_val_edit_legacy_a4.0.jsonl | head -1
