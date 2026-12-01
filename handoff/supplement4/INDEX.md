# 补充实验 4（2×2：层段 × 位移集中度）

- 生成时间：2026-12-01 18:50
- 根目录：`/root/autodl-tmp/my_paper_project/handoff/supplement4/`

| 项 | 状态 | 产物 | 备注 |
|---|---|---|---|
| K4 对齐 | ✅ | — | 4 个值偏差 0.0000 |
| E4.0 可行性扫描 | ✅ | `tables/t_layer_sigma_scan.tsv` | 8 模型逐层；Qwen 的 σ∈[1.8,2.3] 共 21 头，层 19 以外 0 个 |
| E4a deep_concentrated | ✅ | `tables/t_concentrated.tsv` | 71.5 +1.86；136 +2.80；Σσ 41.47（偏差 0.36%） |
| E4b cross_concentrated | ✅ | `tables/t_concentrated.tsv` | 71.5 −0.74；136 −1.97；Σσ 39.64（偏差 4.06%） |
| E4c cross_uniform | ⛔ 不可行 | — | σ∈[1.8,2.3] 在深层外为 0 个，未生成 |
| E4d 集中度指标 | ✅ | `tables/t_concentration_metric.tsv`、`t_sigma_layer_corr.tsv` | 基尼与 ΔF1 秩相关 −0.10/+0.04 |
| E4e 配对检验 | ✅ | `tables/t_paired_2x2.tsv` | 8 行（4 对 × 2 档） |
