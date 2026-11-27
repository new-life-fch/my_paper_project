#!/usr/bin/env bash
# 新缓存上的第三章全部统计（协议与旧版一致：L1 + balanced + C=1.0、k=20、5000 次自助）
set -uo pipefail
cd /root/autodl-tmp/my_paper_project/ch3
export HF_HOME=/root/autodl-tmp/hf_cache HF_DATASETS_OFFLINE=1
LOG=/root/autodl-tmp/my_paper_project/handoff/ch3_headfix/_logs/analysis.log
: > "$LOG"
say(){ echo "==== $(date '+%F %T') $*" | tee -a "$LOG"; }

MAIN8="llama32_3b llama31_8b mistral_7b qwen25_7b llama32_3b_instruct llama31_8b_instruct mistral_7b_instruct qwen25_7b_instruct"

say "significance"
for tag in $MAIN8 llama32_3b_fiqa_bm25; do
  say "  sig $tag"
  python -u scripts/significance.py --suffix _q1500 --only "$tag" --boot 5000 \
      --out "results/significance_${tag}_q1500.json" >> "$LOG" 2>&1
done

say "aggregate (BH family = the 8 main models only; FiQA excluded)"
FILES=""
for tag in $MAIN8; do FILES="$FILES results/significance_${tag}_q1500.json"; done
python -u scripts/aggregate_significance.py --files $FILES \
    --out results/significance_summary_q1500.json >> "$LOG" 2>&1

say "capacity control (8 models)"
for tag in $MAIN8; do
  say "  cap $tag"
  python -u scripts/capacity_control.py \
      --cache "results/cache/${tag}_q1500_instruct" \
      --judge-cache "results/cache/${tag}_q1500_judge" \
      --tag "$tag" --topk 20 --boot 2000 \
      --out "results/capacity_control_${tag}_q1500.json" >> "$LOG" 2>&1
done

say "prompt rewrite + fiqa (internals_vs_output)"
for m in llama32_3b qwen25_7b; do
  for t in terse verbose; do
    python -u scripts/internals_vs_output.py \
        --cache "results/cache/${m}_${t}_q1500_instruct" \
        --judge-cache "results/cache/${m}_${t}_q1500_judge" \
        --out "results/internals_vs_output_${m}_${t}_q1500.json" >> "$LOG" 2>&1
  done
done
python -u scripts/internals_vs_output.py \
    --cache results/cache/llama32_3b_fiqa_bm25_q1500_instruct \
    --judge-cache results/cache/llama32_3b_fiqa_bm25_q1500_judge \
    --out results/internals_vs_output_llama32_3b_fiqa_bm25_q1500.json >> "$LOG" 2>&1

say "ALL DONE"
