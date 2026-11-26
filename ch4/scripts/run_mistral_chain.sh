#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1
TAG=mistral_7b_inst

bash scripts/run_phase1.sh $TAG 2>&1 | tail -6

python - <<'PY'
import json, numpy as np
b=json.load(open('results/probes/mistral_7b_inst_k32_heads.json'))
rng=np.random.default_rng(2025); dirs={}
for k in b['dirs']:
    v=rng.normal(size=128); v=v/np.linalg.norm(v); dirs[k]=v.round(5).tolist()
json.dump({'tag':b['tag'],'K':b['K'],'heads':b['heads'],'dirs':dirs,'sigmas':b['sigmas']},
          open('results/probes/mistral_7b_inst_k32_randdir.json','w'))
print('randdir written')
PY

for A in 2 4; do
  python scripts/30_generate.py --tag $TAG --split val --condition edit --style strict \
     --heads results/probes/${TAG}_k32_heads.json --alpha $A --batch 12 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
  python scripts/31_score.py --pred results/gen/${TAG}_val_edit_strict_a${A}.0.jsonl | head -1
done
python scripts/30_generate.py --tag $TAG --split val --condition edit --style strict \
   --heads results/probes/${TAG}_k32_randdir.json --alpha 4 --batch 12 --tag-out ${TAG}_randdir 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
python scripts/31_score.py --pred results/gen/${TAG}_randdir_val_edit_strict_a4.0.jsonl | head -1

for COND in rag edit; do
  python scripts/30_generate.py --tag $TAG --split test --condition $COND --style strict \
     --heads results/probes/${TAG}_k32_heads.json --alpha 4 --batch 12 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
done
python scripts/31_score.py --pred results/gen/${TAG}_test_rag_strict_a4.0.jsonl | head -1
python scripts/31_score.py --pred results/gen/${TAG}_test_edit_strict_a4.0.jsonl | head -1
