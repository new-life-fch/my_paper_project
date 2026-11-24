# rag_scenario/ — 真实 RAG 场景的探索（多片段）

> **这个文件夹是干什么的**：主论文（`paper/`）的所有测量都在**单片段**提示上做
> （`Document: {p}\nQuestion: {q}\nIs the document relevant? Answer:`）。
> 而真实 RAG 是**一个问题配多个检索片段**，模型要在其中分配注意力。
> 本目录放的是"把问题换到多片段场景后"才产生的脚本与结果，**不属于主论文的证据链**，
> 单独归置以免与单片段结论混在一起。

## 状态的诚实说明

这里的结论**大部分是否定的**，而且**还没有做过生成级评估**（只测了注意力与下一 token
的 KL）。所以它现在是一组**探索性发现**，不是可写进论文的因果结论。

## 脚本

| 脚本 | 作用 |
|---|---|
| `scripts/evidence_attention.py` | 构造 1 金标 + 4 难负例的多片段上下文（顺序逐样本洗牌），测每个 (层, 头) 的**注意力有多少落在金标 span 上**；同时给出"用注意力给 5 段排序时金标排第几"（识别能力）。选头在 val、测量在 test。 |
| `scripts/attention_edit.py` | **B 方案**：在 softmax 之前给金标 span 的 key 加偏置 β（只对选中的头），测编辑层与最后一层的金标注意力变化、以及输出端 KL。含随机 span 对照。 |

两个脚本都依赖 `results/cache/<tag>_q1500_instruct/` 的激活缓存（与主实验共用），
出图/取数全部纯 CPU，只有注意力测量需要 GPU。

```bash
# 前提：已有 results/cache/<tag>_q1500_instruct/{attn,resid}_{train,val,test}.pt
python rag_scenario/scripts/evidence_attention.py \
    --model meta-llama/Llama-3.2-3B \
    --cache results/cache/llama32_3b_q1500_instruct --tag llama32_3b

python rag_scenario/scripts/attention_edit.py \
    --model meta-llama/Llama-3.2-3B \
    --cache results/cache/llama32_3b_q1500_instruct --tag llama32_3b \
    --n-contexts 100 --n-layers 2 --betas=2,4
```

## 结果文件

| 文件 | 内容 |
|---|---|
| `results/evidence_attention_<tag>.json` | 8 个模型：每头 `normalized` 注意力、识别能力（金标排名/top-1/AUC）、位置偏置、上下文内 Spearman、词面重叠基线 |
| `results/attention_edit_llama32_3b.json` | B 方案，编辑最后一行注意力，L15/L18，β=2/4 |
| `results/attention_edit_llama32_3b_allrows.json` | B 方案，编辑**所有** query 行 |
| `results/attention_edit_llama32_3b_combined.json` | B 方案，**所有选中层同时**编辑 |

## 核心数字（备查）

**识别能力**（188 个测试上下文，金标在 5 段中的平均排名，随机 = 3.0）：

| 头集合 | 排名 | top-1 | AUC |
|---|---|---|---|
| 按**注意力**选的 20 头 | 2.04–2.31 | 34.6–44.2% | 0.67–0.74 |
| 按**可解码性**选的 20 头（主论文所用） | 2.29–2.86 | 18.1–41.5% | 0.54–0.68 |
| 纯词面重叠 | 2.72 | 26.6% | — |

**注意力编辑**（3B，100 上下文，β=2）：编辑层金标份额 0.19 → 0.56，
但**最后一层只 +0.006**；随机 span 对照把编辑层份额压到 0.11，
而输出端 KL **随机 span 常比金标更大**。

## 三条必须记住的界限

1. **注意力 ≠ 影响**。注意力质量高不等于该片段的信息被使用（还有 value 与后续层）。
2. **标签是 `is_selected`（相关）**，不是"对生成答案有直接证据"。1 相关 + 4 不相关
   是这个数据能给的最接近构造。
3. **没有生成级评估**。B 方案的端点是注意力份额与下一 token 的 KL，
   "是否改善 RAG 答案"**尚未测量**。

## 与主论文的关系

主论文主张的是**单片段可解码性**（注意力头探针 8/8 胜过输出层表示）。
本目录发现：在多片段竞争下，**可解码性最强的那些头并不是把注意力放在证据上的头**
（重叠 0–3/20），而且注意力被**位置**强烈主导（Qwen 首段 62%）。
这条"信息在哪 vs 模型看哪"的分离是潜在的论文主线，但需要接上生成级证据才成立。
