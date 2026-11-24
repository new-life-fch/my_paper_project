# ch4_legacy/ — 第四章旧实验的只读快照

> **这里的东西不跑、不改、不引用为证据。** 放进来只是为了让"第四章原来是怎么做的"有据可查。
> 新实验在 `ch4_intervention/`，方案见 `ch4_intervention/PLAN.md`。

## 来源

| 子目录 | 原始位置 | 快照时间 | 说明 |
|---|---|---|---|
| `rag_act/` | `/root/autodl-tmp/RAG-ACT`（独立仓库） | 2026-11-24 | 旧主机上的第四章实验代码与笔记 |
| `rag_scenario/` | `paper-A` 分支 `rag_scenario/`（commit `3c047cd`） | 2026-11-24 | 本机做的"多片段 RAG + 注意力编辑"探索，含 300 条生成级实验 |

复制时排除了：`.git`、`__pycache__`、`.ipynb_checkpoints`、`*.log`，以及
`实验相关文件/LLM干预层数与效果分析.docx`（6 MB 二进制，原件仍在
`/root/autodl-tmp/RAG-ACT/实验相关文件/`）。

## 为什么这些代码已经跑不回去了

1. **路径全失效**：`llama_get_activations.py` 里写死 `/root/shared-nvme/RAG-llm/models/...`，那是旧主机的盘。
2. **改了建模文件**：`RAG/llama/modeling_llama.py` 是 vendored 的 Llama 实现，只能在旧 transformers 上跑；新模型（Llama-3.1/3.2、Mistral、Qwen）都不能用。
3. **依赖 baukit + TraceDict**：与当前 `transformers 5.19` / `torch 2.8` 不兼容。
4. **依赖 GLM API**（`zai` 包）构造标签，key 已不可用。
5. **没有特征/探针/数据文件**：仓库里只有代码，`features/`、`probes/`、`data/` 都没进来，所以旧数字无法复算。

## 已知的、促使我们推倒重来的缺陷

这些是读代码读出来的，不是猜的（详见 `ch4_intervention/PLAN.md` §2）：

- **标签与正文不一致**：正文说"模型生成→GLM-4 判对错→对/错两类"，代码实际跑的是
  `tokenized_dataset_noise_contrastive`（干净上下文 vs 噪声上下文，两类都喂 gold 答案）。
- **teacher-forcing 那条路是退化的**：`tokenized_dataset_with_docs_dual` 的正负样本共享
  同一前缀，在 `prompt_end` 提取时激活逐位相同，探针只能到 0.5。
- **300 样本/格、单种子、无 CI**：主表 0.5–1.6pp 的提升全在噪声内。
- **"随机选头崩塌"是范数混淆**：没有做总注入范数匹配。
- **σ 用 train+val**，正文写验证集；**K 网格 {16..96}** 与实际 35/60/120 不一致。

## 还能用的部分

| 东西 | 位置 | 用途 |
|---|---|---|
| RAG 提示模板 | `rag_act/RAG/utils/prompts_templates.py` | 新实验沿用同一措辞，便于与旧结果对读 |
| EM/F1 实现与答案归一化 | `rag_act/RAG/llama_utils.py` 的 `normalize_answer` / `compute_em_f1` / `evaluate_rag_em_f1` | 可直接搬，别重写 |
| 数据构造顺序 | `rag_act/RAG/utils/3_extract_remaining_testset.py` | 1 金 + 4 负、按噪声数分层的逻辑 |
| 生成级实验骨架 | `rag_scenario/scripts/rag_generation.py` | 位置分层、逐条生成、配对比较的框架 |
| 一条血的教训 | `rag_scenario/README.md` | 40 条 pilot 的 ΔF1=+0.043，300 条掉到 +0.008 |
