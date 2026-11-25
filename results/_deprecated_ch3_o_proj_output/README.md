# 已作废：第三章旧结果（o_proj 输出切块）

**作废日期**：2026-11-25
**原因**：第三章的激活缓存由 `scripts/extract_instruct.py` 产生，该脚本读取的是
`self_attn.o_proj.output`（d_model 维、已完成跨头混合），再用
`.view(B,S,n_heads,head_dim)` 切成 `[H,128]`。这些 128 维切片**不是**单头表示，
因此旧结果中的"头级探针""top-20 头""逐头 AUC"等单位无效。

数值重建检验（2026-11-25）：
- 缓存张量与 `o_proj.output.view(H,128)` **逐位相等**（max|Δ| = 0.000e+00）；
- 用 `W_o` 列块重建 `sum_h z_h @ W[:, h*128:(h+1)*128].T` 的相对误差 1.10–1.45（与 ref 同阶），
  即缓存**不是** `o_proj` 输入。

**保留原因**：为便于新旧比对，旧缓存与旧 JSON 原样保留，不再被任何脚本引用。
新结果由 `commit` 之后的 `extract_instruct.py`（读 `o_proj.input`）重新产生，
缓存在 `results/cache/*_q1500_instruct`。

**内容**：
- `cache/`：13 个 instruct 缓存（8 主模型 + FiQA-BM25 + terse/verbose ×2 模型）
- `significance_*.json`、`internals_vs_output_*.json`、`capacity_control_*_q1500.json`：旧结果
- `PAPER_NUMBERS.json`：旧论文数字汇总（副本）
