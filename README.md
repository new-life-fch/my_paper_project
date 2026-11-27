# 论文实验工作区（第三章 + 第四章）

本仓库是学位论文《大语言模型检索增强生成中证据依从性的表征定位与推理时干预方法》
第三、四章的全部实验代码与结果。**2026-11-26 完成目录重整**：第三章（原 `my_paper_project`）与第四章（原临时工作区
`pw_ch4`）合并为当前唯一工作区；分支 `ch4-rebuild` 已并入 `paper-A` 的第三章工作，
目录名沿用 `my_paper_project`。

```
my_paper_project/
├── ch3/                     # 第三章：证据相关性信号的表征定位
│   ├── scripts/             # 现行脚本（12 个）
│   │   └── _legacy/         # 归档脚本（39 个，早期探索/一次性实验）
│   ├── src/                 # 数据加载、缓存路径、环境记录
│   └── results/
│       ├── cache/           # 38 GB 激活缓存（fp16，o_proj.input）+ judge 分数
│       ├── figures/         # 第三章图
│       ├── logs/            # 历史运行日志（51 MB）
│       └── *.json           # significance / capacity_control / internals 结果（约 45 个）
├── ch4/                     # 第四章：头级激活干预 EvidITI
│   ├── scripts/             # 20 抽取、30 生成、40 探针、45/46 方向、60-72 分析、80 桥接/作图
│   ├── data/                # 上下文、答案、逐头激活（14 GB）
│   ├── results/             # probes/ 探针、gen/ 生成、score/ 打分、figures/ 图
│   └── PLAN.md              # 第四章实验计划与决策记录（权威）
├── handoff/ch3_headfix/     # 第三章读取位置修复的完整交付包（裁决/表格/图/复现）
├── _archive/                # 归档区（不入库）
│   ├── ch3_o_proj_output/cache/   # 旧缓存 38 GB（o_proj.output 切块，已作废）
│   ├── ch3_o_proj_output_json/    # 旧结果 JSON
│   └── rag_scenario/              # 早期 RAG 场景实验
├── tools/tectonic           # LaTeX 引擎（本地二进制，不入库）
├── requirements.txt
└── README.md
```

---

## 一、第三章（ch3/）

**任务**：在 8 个模型（4 基座 + 4 指令）上比较四种读出器——零样本判读、末层表示探针、
最佳残差层探针、头级探针（top-20 头拼接，2,560 维）——判断证据相关性信号在哪里最可解码。

**数据**：MS MARCO v1.1，1,500 查询，查询级 70/15/15 划分
（1,050 / 225 / 225 查询 → 5,218 / 1,121 / 1,117 训练三元组）。

**关键修复（2026-11-25）**：`scripts/extract_instruct.py` 原先读 `o_proj.output`
（已完成跨头混合，`view(H,128)` 切出的不是头），已改为读 `o_proj.input`。
全部 13 个缓存重抽、8 个模型重算。旧缓存在 `_archive/ch3_o_proj_output/`，**不要再引用**。

**重算后的主要数字**（test AUC）：

| 读出器 | 区间（8 模型） |
|---|---|
| 零样本判读 | 0.545 – 0.660 |
| 末层表示探针 | 0.536 – 0.612 |
| 最佳残差层探针 | 0.606 – 0.655 |
| 头级探针 | 0.663 – 0.709 |

- 头级 − 末层：**8/8 显著，+0.053 ~ +0.143**（BH 后 8/8，q ≤ 0.0044）
- 最佳残差 − 末层：3/8 显著；末层 − 判读：0/8（"纯训练"否定性结论）
- 容量匹配（末层切 128 维块选 20）：头级领先 **7/8**（+0.036 ~ +0.124）

**复现**：

```bash
cd ch3
python scripts/extract_instruct.py --model meta-llama/Llama-3.2-3B --n-queries 1500 \
    --out results/cache/llama32_3b_q1500_instruct
python scripts/llm_judge.py --model meta-llama/Llama-3.2-3B --n-queries 1500 \
    --out results/cache/llama32_3b_q1500_judge
python scripts/significance.py --suffix _q1500 --only llama32_3b --boot 5000 \
    --out results/significance_llama32_3b_q1500.json
python scripts/aggregate_significance.py --files results/significance_*_q1500.json \
    --out results/significance_summary_q1500.json
python scripts/capacity_control.py --cache results/cache/llama32_3b_q1500_instruct \
    --judge-cache results/cache/llama32_3b_q1500_judge --tag llama32_3b --topk 20 \
    --out results/capacity_control_llama32_3b_q1500.json
```

完整的修复与新旧对比见 `handoff/ch3_headfix/`（先读 `INDEX.md`，再读 `00_verdict.md`）。

---

## 二、第四章（ch4/）

**方法**：EvidITI——在 `o_proj` 输入端按头注入 `α·σ·v`（质心方向），
靶点为按依从性探针 AUC 选出的 top-32 头，三级标签筛选（L0 干净正确 → L1 含噪 → L2 只在 L0 训练）。

**主要结果**（验证集 545 / 测试集 2,790）：

| 模型 | 基线 F1 | 干预 F1 | ΔF1 [95% CI] |
|---|---|---|---|
| Llama-3.2-3B-Instruct | 41.15 | 40.65 | −0.51 [−1.71, +0.69] |
| Llama-3.1-8B-Instruct | 44.52 | 45.61 | +1.08 [−0.37, +2.44] |
| Qwen2.5-7B-Instruct | 35.04 | 38.58 | **+3.54 [+2.81, +4.27]** |
| Mistral-7B-Instruct-v0.3 | 38.56 | 39.35 | +0.80 [−0.67, +2.25] |

机制：输出抑制率与增益的 Pearson r = 0.96；方向消融显示只有"质心差"方向有效
（探针法向与"干净−噪声"方向均无效）；噪声扫描（1→9 段）增益平坦 +3.2 ~ +3.9。

**复现**：见 `ch4/PLAN.md` 与 `ch4/scripts/`（`20_extract → 40_probe → 45/46 → 30_generate → 31_score → 60_analyze`）。

---

## 三、两章衔接

- 描述性比对：两章 top-20 / top-32 交集 1–8（随机期望 0.62–0.95），逐头 AUC Spearman +0.29 ~ +0.69。
- 因果比对：把第 3 章相关性头当干预靶点，ΔF1 = **+2.47 / +2.55**（范数 71.5 / 136），
  与本章头（+2.15 / +3.11）同档、高于随机头（+1.73 / +2.84）——**方向比靶点重要**。
  这一结论与 2026-11-25 之前的旧版（第 3 章头"最差靶点"）相反，旧值已作废。

---

## 四、环境

- GPU：RTX 4080 SUPER 32 GB
- torch 2.8.0+cu128、transformers 5.19.0、nnsight 0.7.0、scikit-learn 1.9.1、numpy 2.3.2
- `HF_HOME=/root/autodl-tmp/hf_cache`（模型与数据集缓存在数据盘）
- 代理：`source /etc/network_turbo`（仅下载时需要）

## 五、其他

- `tools/tectonic`：编译论文用的 LaTeX 引擎，本地二进制，未纳入 git；论文源码在
  `/root/autodl-tmp/big-paper/`。
- 归档脚本 `ch3/scripts/_legacy/`：保留备查，不再维护；其中 `build_status.py`、
  `selfcheck.py` 依赖已删除的 `docs/`、`STATUS.md`，无法直接运行。
- 旧的独立工作区（原 `pw_ch4`）已并入本目录并删除，当前只有一个工作区。
