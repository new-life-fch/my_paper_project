#!/usr/bin/env bash
# 重新抽取第三章全部 instruct 缓存（读 o_proj.input）
set -uo pipefail
cd /root/autodl-tmp/my_paper_project/ch3
export HF_HOME=/root/autodl-tmp/hf_cache
export HF_DATASETS_CACHE=/root/autodl-tmp/hf_cache/datasets
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_XET=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run() {
  local name="$1"; shift
  echo "==== $(date '+%F %T') START $name"
  python -u scripts/extract_instruct.py "$@" >> "$LOG" 2>&1
  echo "==== $(date '+%F %T') END   $name  (rc=$?)"
}

LOG=/root/autodl-tmp/my_paper_project/handoff/ch3_headfix/_logs/extract_all.log
: > "$LOG"

run llama32_3b          --model meta-llama/Llama-3.2-3B          --n-queries 1500 --out results/cache/llama32_3b_q1500_instruct
run llama32_3b_instruct --model meta-llama/Llama-3.2-3B-Instruct --n-queries 1500 --out results/cache/llama32_3b_instruct_q1500_instruct
run llama31_8b          --model meta-llama/Llama-3.1-8B          --n-queries 1500 --out results/cache/llama31_8b_q1500_instruct
run llama31_8b_instruct --model meta-llama/Llama-3.1-8B-Instruct --n-queries 1500 --out results/cache/llama31_8b_instruct_q1500_instruct
run mistral_7b          --model mistralai/Mistral-7B-v0.3        --n-queries 1500 --out results/cache/mistral_7b_q1500_instruct
run mistral_7b_instruct --model mistralai/Mistral-7B-Instruct-v0.3 --n-queries 1500 --out results/cache/mistral_7b_instruct_q1500_instruct
run qwen25_7b           --model Qwen/Qwen2.5-7B                  --n-queries 1500 --out results/cache/qwen25_7b_q1500_instruct
run qwen25_7b_instruct  --model Qwen/Qwen2.5-7B-Instruct         --n-queries 1500 --out results/cache/qwen25_7b_instruct_q1500_instruct
run llama32_3b_fiqa_bm25 --model meta-llama/Llama-3.2-3B --dataset beir:fiqa --n-queries 1500 --max-passages 5 --seed 42 --out results/cache/llama32_3b_fiqa_bm25_q1500_instruct
run llama32_3b_terse    --model meta-llama/Llama-3.2-3B --prompt-template terse   --n-queries 1500 --out results/cache/llama32_3b_terse_q1500_instruct
run llama32_3b_verbose  --model meta-llama/Llama-3.2-3B --prompt-template verbose --n-queries 1500 --out results/cache/llama32_3b_verbose_q1500_instruct
run qwen25_7b_terse     --model Qwen/Qwen2.5-7B --prompt-template terse   --n-queries 1500 --out results/cache/qwen25_7b_terse_q1500_instruct
run qwen25_7b_verbose   --model Qwen/Qwen2.5-7B --prompt-template verbose --n-queries 1500 --out results/cache/qwen25_7b_verbose_q1500_instruct
echo "==== ALL DONE $(date '+%F %T')"
