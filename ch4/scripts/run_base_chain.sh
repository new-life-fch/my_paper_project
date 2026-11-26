#!/usr/bin/env bash
# 4 个 base 模型：phase1 + val 干预（α=4）+ 随机对照
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1
for TAG in llama32_3b llama31_8b mistral_7b qwen25_7b; do
  echo "######## $TAG phase1"
  bash scripts/run_phase1.sh $TAG 2>&1 | tail -5
  python - "$TAG" <<'PY'
import json, sys, numpy as np
tag=sys.argv[1]
b=json.load(open(f'results/probes/{tag}_k32_heads.json'))
rng=np.random.default_rng(2025); dirs={}
for k in b['dirs']:
    v=rng.normal(size=128); v=v/np.linalg.norm(v); dirs[k]=v.round(5).tolist()
json.dump({'tag':tag,'K':b['K'],'heads':b['heads'],'dirs':dirs,'sigmas':b['sigmas']},
          open(f'results/probes/{tag}_k32_randdir.json','w'))
print('randdir written', tag)
PY
  echo "######## $TAG val edits"
  for A in 2 4; do
    python scripts/30_generate.py --tag $TAG --split val --condition edit --style strict \
      --heads results/probes/${TAG}_k32_heads.json --alpha $A --batch 12 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
    python scripts/31_score.py --pred results/gen/${TAG}_val_edit_strict_a${A}.0.jsonl | head -1
  done
  python scripts/30_generate.py --tag $TAG --split val --condition edit --style strict \
     --heads results/probes/${TAG}_k32_randdir.json --alpha 4 --batch 12 --tag-out ${TAG}_randdir 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
  python scripts/31_score.py --pred results/gen/${TAG}_randdir_val_edit_strict_a4.0.jsonl | head -1
done
echo "######## BASE DONE"
