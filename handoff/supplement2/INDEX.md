# 补充实验 2（σ vs AUC）

- 生成时间：2026-12-01 17:15
- 根目录：`/root/autodl-tmp/my_paper_project/handoff/supplement2/`
- 问题：靶点效果由"σ"还是"读出 AUC"决定

## 完成情况

| 项 | 状态 | 产物 | 备注 |
|---|---|---|---|
| K4 对齐 | ✅ | — | 14 个复算值偏差 0.0000 |
| E1a sigma_max_among_high_auc | ✅ | `tables/t_sigma_ctrl.tsv` | 71.5: +2.94；136: +4.49；Σσ=117.6 |
| E1b sigma_top20 | ✅ | `tables/t_sigma_ctrl.tsv` | 71.5: +3.01；136: +4.31；Σσ=126.7；与 E1a 重叠 18/20 |
| 9 点 σ–效应相关 | ✅ | `tables/t_sigma_vs_effect.tsv` | Spearman 0.840（71.5）/ 0.824（136） |
| E2 8B 两条件 | ✅ | `tables/t_8b_extra.tsv` | bottom +0.72、randearly +0.01（α=4） |

## 文件

- `00_verdict.md`：6 条裁决
- `01_protocol.md`：抽样规则、σ 定义、α 反解
- `tables/`：三张 TSV
- `repro.md`、`open_questions.md`
- `_sigma.py`、`_e1.py`、`_tables.py`：可复跑脚本
