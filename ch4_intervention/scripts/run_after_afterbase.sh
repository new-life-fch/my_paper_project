#!/usr/bin/env bash
# 等 after-base（E7 + 8B test）跑完，再跑 E3
set -uo pipefail
cd "$(dirname "$0")/.."
MARK=results/gen/llama31_8b_inst_test_edit_strict_a4.0.jsonl
for i in $(seq 1 420); do
  if [ -f "$MARK" ] && [ "$(wc -l < "$MARK")" -ge 3450 ]; then
    if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
      echo "[after-afterbase] GPU idle, starting E3"; break
    fi
  fi
  sleep 60
done
bash scripts/run_e3.sh
