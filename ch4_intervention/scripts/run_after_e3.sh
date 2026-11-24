#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
MARK=results/gen/qwen25_7b_inst_sweep_n9_edit_strict_a4.0.jsonl
for i in $(seq 1 300); do
  if [ -f "$MARK" ] && [ "$(wc -l < "$MARK")" -ge 800 ]; then
    if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
      echo "[after-e3] GPU idle, starting E7-norm"; break
    fi
  fi
  sleep 60
done
bash scripts/run_e7norm.sh
