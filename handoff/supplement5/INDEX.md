# 补充实验 5（方向质量 / AUC 第 21–40 名）

- 生成时间：2026-12-01 19:40
- 根目录：`/root/autodl-tmp/my_paper_project/handoff/supplement5/`

| 项 | 状态 | 产物 | 备注 |
|---|---|---|---|
| K4 对齐 | ✅ | — | 8 个值偏差 0.0000 |
| E5a 逐头方向质量 | ✅ | `tables/t_dir_quality.tsv`（9 条件 × 20 头 = 180 行） | cos(B=200 查询自助)、Cohen's d、Sarle 系数 |
| E5a 条件汇总 | ✅ | `tables/t_dir_quality_summary.tsv`（9 行） | 含 ΔF1 两档 |
| E5b-1 rank21_40 | ✅ | `tables/t_rank21.tsv` | 71.5 −0.90；136 −2.58；α=35.1/66.8 |
| E5b-2 rank41_60 | ⛔ 未做 | — | 预设条件（rank21_40 ≥ +2.0）不满足，梯度假设否证 |
| E5b 配对 | ✅ | `tables/t_paired_rank21.tsv` | 4 行（2 对 × 2 档） |

## 文件

- `00_verdict.md`：6 条裁决
- `01_protocol.md`：自助设置、d′ 定义、排名规则、α 反解
- `repro.md`、`open_questions.md`
- `_e5a.py`、`_e5_tables.py`
