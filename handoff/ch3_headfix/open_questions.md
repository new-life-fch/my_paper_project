# 需要作者拍板的事项

1. **`src/activations.py` 的同类错误要不要一并修？**
   该文件第 56/61/121/125 行同样读 `o_proj.output` 再 `view(H,128)`，但只被
   `initial_validation.py` 引用，不参与论文结果链路。本次按"只改一处"的要求未动它。
   建议：要么修掉，要么在文件头标注"仅供早期探索，勿用于论文结果"。

2. **旧 `resid_*.pt` 没有逐位比对。**
   重抽时 `resid` 与 `attn` 一起写回原路径，旧 resid 未留副本，因此无法证明
   "resid 完全没变"。逻辑上读取位置（`layers[i].output`）未改，应当一致；
   若需要严格证明，可从 `_deprecated_ch3_o_proj_output/cache/` 里读旧 resid 与新 resid 比一次
   （旧缓存仍完整保留）。

3. **第四章 4.4.6 / 衔接章的文字要跟着改。**
   旧文里"第 3 章按相关性 AUC 选出的 top-20 头"在修复后才真正成立；
   同时"第 3 章头作靶点 +0.48 / −2.04"这两行是用**旧（非头）**索引跑出来的，
   本轮已用真头重跑，数值见 `tables/t_ch4_target.tsv`。正文措辞需作者统一。

4. **BH 族是否包含 FiQA？**
   本轮沿用论文口径：BH 族 = 同一对比 × 8 个主模型，FiQA 单列不入族。
   若审稿人要求"所有数据集一起校正"，需要重算 q 值（脚本支持，但族变小会改变结论）。

5. **judge 缓存未重抽。**
   `llm_judge.py` 只读 logits（yes/no 概率），与头级激活无关，因此沿用旧缓存。
   若要求"全链路重跑"，需重跑 `llm_judge.py`（8 模型 × 7,456 条，纯 GPU 前向，约 1–1.5 h）。

6. **旧结果保留策略。**
   旧缓存与旧 JSON 已移到 `results/_deprecated_ch3_o_proj_output/`（38 GB，未删除）。
   是否长期保留由作者决定；删除后旧数值只能从 `_old_snapshot/` 的 JSON 里查到。

7. **`internals_vs_output.py` 与 `significance.py` 的协议差异。**
   前者用 L1 选头 + 不标准化拼接（与后者一致），但它报告的 `resid_best_layer` 是
   **在 test 上 argmax**（字段名带 `DO_NOT_REPORT`），论文不应引用该字段。
   本轮的深度剖面用 val 选层、test 报告，已避开这一点。

8. **提示改写实验只覆盖 2 个模型（llama32_3b、qwen25_7b）。**
   与旧版一致。若要在 8 个模型上都做，需要再抽 6 个缓存（约 1.5 h）。
