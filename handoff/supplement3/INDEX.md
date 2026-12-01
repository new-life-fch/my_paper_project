# 补充实验 3（bottom 的 0.4–1.1 pp 是真差异还是噪声）

- 生成时间：2026-12-01 18:15
- 根目录：`/root/autodl-tmp/my_paper_project/handoff/supplement3/`

| 项 | 状态 | 产物 | 备注 |
|---|---|---|---|
| K4 对齐 | ✅ | — | 8 个值偏差 0.0000 |
| E3a 配对检验 | ✅ | `tables/t_paired_highsigma.tsv` | 5 对 × 2 档 + E3b 后补 2 对 × 2 档 = 14 行 |
| E3b-A deep_sigma_matched | ✅ | `tables/t_layer_ctrl.tsv` | 71.5: +2.14；136: +2.44；Σσ 40.05（偏差 3.07%） |
| E3b-B mixed_sigma_matched_disjoint | ✅ | `tables/t_layer_ctrl.tsv` | 71.5: +2.94；136: +1.82；Σσ 18.75（偏差 54.6%，受层约束） |
| E3c Σσ 分组 | ✅ | `tables/t_sigma_groups.tsv` | 6 行（3 组 × 2 档） |

## 文件

- `00_verdict.md`：5 条裁决
- `01_protocol.md`：E3b 两个选择规则逐步描述、实际 Σσ 与偏差、层分布
- `repro.md`、`open_questions.md`
- `_e3a.py`、`_e3b.py`、`_e3b_tables.py`、`_e3c.py`
