#!/usr/bin/env bash
# 20 个随机方向的零分布（val, alpha=4），用来给真实方向的效应定分位
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1
TAG=${1:?usage: run_random_null.sh TAG [N]}
N=${2:-20}
K=32
python - "$TAG" "$K" "$N" <<'PY'
import json, sys, numpy as np
tag, k, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
b=json.load(open(f'references') ) if False else json.load(open(f'results/probes/{tag}_k{k}_heads.json'))
rng=np.random.default_rng(7)
for i in range(n):
    dirs={}
    for key in b['dirs']:
        v=rng.normal(size=128); v=v/np.linalg.norm(v); dirs[key]=v.round(5).tolist()
    json.dump({'tag':tag,'K':b['K'],'heads':b['heads'],'dirs':dirs,'sigmas':b['sigmas']},
              open(f'results/probes/{tag}_k{k}_rand{i:02d}.json','w'))
print('wrote', n, 'random direction files')
PY
for i in $(seq -w 0 $((N-1))); do
  python scripts/30_generate.py --tag $TAG --split val --condition edit --style strict \
      --heads results/probes/${TAG}_k${K}_rand${i}.json --alpha 4 --batch 12 \
      --tag-out ${TAG}_randnull${i} 2>&1 | grep -v "Loading weights\|tokenization" | tail -1
  python scripts/31_score.py --pred results/gen/${TAG}_randnull${i}_val_edit_strict_a4.0.jsonl | head -1
done
