#!/usr/bin/env bash
# 2x2：头集合 {ch4, random} × 方向 {com, random}，范数匹配 71.5 与 136
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1
TAG=qwen25_7b_inst

python - <<'PY'
import json, numpy as np
rng=np.random.default_rng(99)
for src in ['ch4','rand']:
    b=json.load(open(f'results/probes/qwen25_7b_inst_k20_{src}.json'))
    dirs={}
    for k in b['dirs']:
        v=rng.normal(size=128); v=v/np.linalg.norm(v); dirs[k]=v.round(5).tolist()
    out=dict(b); out['dirs']=dirs; out['note']='random direction, same heads/sigmas'
    json.dump(out, open(f'results/probes/qwen25_7b_inst_k20_{src}_rdir.json','w'))
    print('wrote', src)
PY

for NORM in 71.5 136.0; do
  for SRC in ch4 rand; do
    echo "== heads=$SRC dir=random norm=$NORM"
    python scripts/30_generate.py --tag $TAG --split val --condition edit --style strict \
      --heads results/probes/${TAG}_k20_${SRC}_rdir.json --target-norm $NORM --alpha 4 --batch 12 \
      --tag-out ${TAG}_k20${SRC}rdir_nm${NORM} 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
    f=$(ls results/gen/${TAG}_k20${SRC}rdir_nm${NORM}_val_edit_strict_a*.jsonl | head -1)
    python scripts/31_score.py --pred "$f" | head -1
  done
done
echo "######## E7 2x2 DONE"
