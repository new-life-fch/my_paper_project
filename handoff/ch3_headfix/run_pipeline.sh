#!/usr/bin/env bash
# 等缓存抽完 -> 统计 -> 表格数据 -> 图表 -> 第四章靶点重跑 -> 表格
set -uo pipefail
H=/root/autodl-tmp/my_paper_project/handoff/ch3_headfix
LOG=$H/_logs/pipeline.log
: > "$LOG"
say(){ echo "==== $(date '+%F %T') $*" | tee -a "$LOG"; }

say "wait for extraction"
for i in $(seq 1 240); do
  grep -q "ALL DONE" "$H/_logs/driver.log" && break
  sleep 60
done
say "extraction done (or timeout)"

bash "$H/run_analysis_all.sh" >> "$LOG" 2>&1

cd /root/autodl-tmp/my_paper_project/ch3
export HF_HOME=/root/autodl-tmp/hf_cache HF_DATASETS_OFFLINE=1
say "build per-model reader tables"
python -u "$H/_scripts/build_tables_data.py" --out "$H/_work" >> "$LOG" 2>&1

cd /root/autodl-tmp/my_paper_project/ch4
say "refresh ch3 head ranking for bridge"
python -u scripts/80_bridge_b.py --out results/bridge_b.json >> "$LOG" 2>&1
say "build ch3-heads target file (qwen, k=20)"
python -u scripts/46_alt_heads.py --tag qwen25_7b_inst --source ch3 --k 20 >> "$LOG" 2>&1

for NORM in 71.5 136.0; do
  say "E7 rerun ch3_heads norm=$NORM"
  python -u scripts/30_generate.py --tag qwen25_7b_inst --split val --condition edit \
     --style strict --heads results/probes/qwen25_7b_inst_k20_ch3.json \
     --target-norm "$NORM" --alpha 4 --batch 12 \
     --tag-out qwen25_7b_inst_k20ch3 >> "$LOG" 2>&1
  f=$(ls results/gen/qwen25_7b_inst_k20ch3_nm${NORM}_val_edit_strict_a*.jsonl 2>/dev/null | tail -1)
  [ -n "$f" ] && python -u scripts/31_score.py --pred "$f" >> "$LOG" 2>&1
done

say "compute ch4 target table"
python -u "$H/_scripts/compute_ch4_target.py" >> "$LOG" 2>&1

say "figures"
python -u "$H/_scripts/make_figures.py" >> "$LOG" 2>&1

say "emit tables"
python -u "$H/_scripts/emit_tables.py" >> "$LOG" 2>&1

say "PIPELINE DONE"
