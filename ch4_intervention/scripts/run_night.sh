#!/usr/bin/env bash
# 夜间队列：base 体检 -> 4 模型方向对比赛 -> Qwen 随机零分布
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_HUB_OFFLINE=1
echo "######## base health"
bash scripts/run_base_health.sh || echo "[warn] base health failed"
echo "######## directions"
bash scripts/run_all_directions.sh || echo "[warn] directions failed"
echo "######## random null (qwen)"
bash scripts/run_random_null.sh qwen25_7b_inst 20 || echo "[warn] random null failed"
echo "######## ALL DONE"
