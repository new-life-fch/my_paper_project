# 补充实验交付包（T1–T14）

- 生成时间：2026-11-30
- 根目录：`/root/autodl-tmp/my_paper_project/handoff/supplement/`
- 约束：不改论文、不改方法、不重抽第 3 章缓存（T11 只新训探针）

## 逐项状态

| 项 | 状态 | 产物 | 备注 |
|---|---|---|---|
| T1 靶点消融 7 条件 × 2 注入量 | ✅ | `ch4/t_target_ext.tsv`（14 行） | 新增 bottom/randearly 4 次生成；旧 5 条件沿用分数；抽查 +1.7407 vs +1.7339 |
| T2 3B-Instruct 测试集 | ✅ | `ch4/t_test4.tsv` | 2 次生成（rag/edit，2,790 可答） |
| T3 第三章 6 组对比 | ✅ | `ch3/t_contrasts6.tsv`（48 行） | 复用既有缓存与探针口径，逐查询分数本轮确定性复算 |
| T4 配对差值与等价 | ✅ | `ch4/t_paired_diff.tsv`、`ch4/t_equiv.tsv` | 28 对 |
| T5 抑制率口径与负例成分 | ✅ | `ch4/t_suppression_defs.tsv`、`ch4/t_negcomposition.tsv` | 三种口径 + 前缀口径对照 |
| T6 溯源 JSON 拷贝 | ✅ | `raw/`（24 个） | 原样复制 |
| T7 8B 复现 7 条件 | ✅ | `ch4/t_target_repl.tsv`（14 行） | 额外补 α=4 自然档诊断（`t_target_nat.tsv`） |
| T8 选择压力匹配 | ✅ | `ch3/t_selection_ctrl.tsv`（24 行） | 块宽 4–5 |
| T9 逐头集成 | ✅ | `ch3/t_unit_ensemble.tsv`（16 行） | 对称两组 |
| T10 噪声/长度分离 | ✅ | `ch4/t_noise_length.tsv` | 2 组新上下文 × rag/edit |
| T11 标签对照 | ✅（替代口径） | `ch4/t_label_ctrl.tsv` | 无段落级相关性标注，用 gold_slot==0 代理 |
| T12 随机方向 200 | ✅ | `ch4/t_randdir200.tsv` | 200 个全部完成（21:38）；真实方向 +2.78 处于 99.5 分位，p=0.0100 |
| T13 FiQA 补齐 | ✅ | `ch3/t_fiqa_full.tsv` | 含 best_resid 与 head−final CI |
| T14 测试集逐头 AUC | ✅ | `ch3/t_perhead_test.tsv`（7,008 行） | 8 模型 × L×H |

## 文件

- `00_verdict.md`：11 条裁决（原值 → 新值 → 裁决）
- `01_protocol.md`：协议冻结、对齐核查（K4）、α 反解、基线 sha256
- `ch4/`、`ch3/`：按章分的 TSV
- `raw/`：T6 的溯源 JSON
- `repro.md`：命令、耗时、环境
- `open_questions.md`：需作者拍板的事项
- `_*.py`：本轮所有生成脚本（`_t1.py` … `_t14.py`、`_k4_check.py`、`_finalize.py`），可直接重跑
