#!/usr/bin/env bash
# 等夜间队列（方向赛 + 随机零分布）跑完，再跑 4 个 base 模型
set -uo pipefail
cd "$(dirname "$0")/.."
MARK=results/gen/qwen25_7b_inst_randnull19_val_edit_strict_a4.0.jsonl
for i in $(seq 1 360); do   # 最多等 6 小时
  if [ -f "$MARK" ] && [ "$(wc -l < "$MARK")" -ge 700 ]; then
    echo "[after-night] marker complete -> starting base chain"
    break
  fi
  sleep 60
done
# 确认没有别的 GPU 任务
while pgrep -f "30_generate.py|20_extract.py|40_probe.py" > /dev/null; do sleep 60; done
bash scripts/run_base_chain.sh
echo "[after-night] BASE CHAIN DONE"
