# INDEX — 第三章头级激活修复包

- **生成时间**：2026-11-26 02:04（CST）
- **根目录**：`/root/autodl-tmp/my_paper_project/handoff/ch3_headfix/`
- **一句话**：把第三章的激活读取从 `o_proj.output` 改成 `o_proj.input` 后，13 个缓存全部重抽、
  8 个模型全部重算；核心结论"头级 > 末层，8/8"**存活**，但有两处需要改写（容量匹配 8/8→7/8；
  第四章"第 3 章头是最差靶点"被推翻）。

---

## 一、先读哪几份

| 顺序 | 文件 | 作用 |
|---|---|---|
| 1 | [`00_verdict.md`](00_verdict.md) | 12 条断言的 原值→新值→裁决（决定怎么改论文） |
| 2 | [`01_fix.md`](01_fix.md) | 改了什么、为什么、怎么验证的（含重建检验数值） |
| 3 | [`02_narration.md`](02_narration.md) | 可直接写进正文的 11 条描述性事实 |
| 4 | [`tables/`](tables/) | 7 张 TSV（见下） |
| 5 | [`figures/`](figures/) | 5 张图 + 说明 |
| 6 | [`repro.md`](repro.md) | commit、命令、耗时、sha256、环境 |
| 7 | [`open_questions.md`](open_questions.md) | 需要作者拍板的 8 件事 |

---

## 二、表格

| 文件 | 行数 | 内容 | 对应论文 |
|---|---|---|---|
| `tables/t_readers.tsv` | 16（8 模型 × val/test） | 四读出器 AUC | tab:ch3-main |
| `tables/t_edges.tsv` | 32（4 对比 × 8 模型） | 效应量、CI、p、q、是否过 BH | tab:ch3-edges |
| `tables/t_controls.tsv` | 53 | 容量匹配 / 逐块集成 / MLP / 提示改写 / FiQA | tab:ch3-controls |
| `tables/t_heads.tsv` | 7,008（Σ L×H） | 逐头 val AUC、排名、是否入选 top-20 | 图 + 第四章衔接 |
| `tables/t_ch4_bridge.tsv` | 4 | 两章 top-20/top-32 交集、Spearman、深度 | tab:heads |
| `tables/t_ch4_target.tsv` | 10（5 条件 × 2 范数） | 靶点消融 ΔF1 | tab:target |
| `tables/misc_numbers.tsv` | 65 | 正文散落数字 | 各处 |

格式：UTF-8、Tab 分隔、首行表头、末行 `#` 注释；数值 4 位小数，p/q 4 位有效数字
（<1e-4 写 `<1e-4`），缺失写 `NA`（已校验：0 个空单元格、0 行列数不符）。

---

## 三、验收自检

1. **行数与模型数**：`t_readers` 16 行 = 8 模型 × 2 split；`t_edges` 32 行 = 4 对比 × 8 模型；
   `t_heads` 7,008 行 = 2×(28×24) + 4×(32×32) + 2×(28×28)，逐模型 L×H 全量 ✅
2. **12 条断言**：`00_verdict.md` 每条均有原值、新值、裁决；两处翻转已标"影响" ✅
3. **五张图**：沿用原名 `ch3-readers / ch3-forest / ch3-depth / ch3-grid / ch3-pair .pdf`，
   长宽比 6.2–9.6 × 3.4–4.4 英寸（与 0.86\textwidth 版面兼容），`figures/README.md` 每图四问齐备 ✅
4. **复现**：`repro.md` 含前后 commit、一行 diff、命令、日志路径、实测耗时、
   13 个缓存的 sha256、torch/transformers/nnsight 版本、GPU 型号、重建验证 ✅
5. **新旧差异**：见 `00_verdict.md` 末尾汇总表（✅5 / 🔢2 / ✏️2 / ❌1，另 2 条为 ✅）✅

---

## 四、最需要关注的三件事

1. **核心结论没塌**：头级 − 末层 8/8 显著，区间 +0.053~+0.143（旧 +0.059~+0.148），
   8 个模型全部为正，BH 后仍全部通过。
2. **容量匹配从 8/8 变成 7/8**：Qwen2.5-7B-Instruct 的差值 +0.036，CI [−0.0005, +0.0756]。
   正文若写"8/8 显著"，必须改。
3. **第四章"第 3 章头是最差靶点"翻转**：用真头重跑后，第 3 章头 +2.47 / +2.55，
   与本章头（+2.15 / +3.11）同档、高于随机头（+1.73 / +2.84）。这一条影响
   第 4 章 4.4.6 与两章衔接章的论证，需要作者决定改写方式。

---

## 五、目录结构

```
ch3_headfix/
├── INDEX.md                  # 本文件
├── 00_verdict.md             # 12 条裁决
├── 01_fix.md                 # 修复与验证
├── 02_narration.md           # 可写进论文的事实
├── repro.md                  # 复现说明
├── open_questions.md         # 待拍板事项
├── run_extract_all.sh        # 重抽 13 个缓存
├── run_analysis_all.sh       # significance / aggregate / capacity / internals
├── run_pipeline.sh           # 全流水（抽取→统计→表→图）
├── tables/                   # 7 张 TSV
├── figures/                  # 5 张 PDF + README.md
├── _work/                    # 逐模型中间结果（四读出器 / 逐头 AUC）
├── _scripts/                 # 生成脚本（建表、画图、桥接、靶点、facts、emit）
├── _logs/                    # 抽取与统计日志
├── _old_snapshot/            # 旧结果 JSON 副本（用于 00_verdict 的"原值"）
└── results/ch4_target.json   # 第四章靶点消融的新数字
```
