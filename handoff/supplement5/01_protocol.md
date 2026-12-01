# 01 协议与指标定义

## 1. 冻结协议

方向 = 训练集正负质心差（单位化）；σ = 训练集沿方向投影的标准差；K=20；
α = target_norm / Σσ；贪心解码、max_new_tokens=32；prompt 模板不变；
自助 B=5,000、查询级配对、种子 2025。

## 2. E5a 指标

训练集：`ch4/data/acts/qwen25_7b_inst/train.npz` 与 `labels_train.jsonl` 对齐，**3,492 行 = 3,492 个查询**
（每个查询恰好一行）。

1. **cos（方向稳定性）**：以查询为单位有放回抽 3,492 个查询（B=**200**，`np.random.default_rng(2025)`），
   每次用被抽中查询的行重算 com 方向，与全量数据方向算余弦；报 200 次的均值/最小值/标准差。
2. **Cohen's d（可分性）**：把全部训练行投影到全量单位方向 v 上，
   d = (mean_pos − mean_neg) / pooled_sd（pooled 用两组样本方差按自由度合并）。
3. **Sarle 双峰系数**：BC = (g1² + 1) / (g2 + 3)，g1 为偏度、g2 为超额峰度；BC > 0.555 提示双峰。
4. `shift_alpha_sigma` = α(71.5 档) × σ_h；表内 alpha 列统一取 71.5 档（note 已注明）。

## 3. E5b 排名规则

- 逐头验证集 AUC 来自 `results/probes/qwen25_7b_inst.json` 的 `auc_matrix`（784 头）；
- **升序**排列（AUC 最低在前）；bottom = 第 1–20 名；rank21_40 = 第 **21–40** 名；
  rank41_60 = 第 41–60 名（未生成）。
- 方向与 σ 按标准流程逐头计算；α 由总注入量反解。

实际：rank21_40 的 AUC 0.508–0.517，Σσ = **2.0367**，层 0–13（12 层），与 bottom 交集 0。
rank41_60（备用）AUC 0.5174–0.5208，Σσ = 3.6960，层 0–26。

## 4. α 反解

| 条件 | Σσ | α@71.5 | α@136.0 |
|---|---|---|---|
| rank21_40 | 2.0367 | 35.1053 | 66.7738 |

（α 很大是因为这些头 σ 极小，属同一"小 σ 过驱动"区间，与 E3b-B 的情形一致。）

## 5. 数据与环境

基线 `qwen25_7b_inst_val_rag_strict_a0.0.jsonl`，545 条可答。
RTX 4080 SUPER；torch 2.8.0+cu128；transformers 5.19.0；scikit-learn 1.9.1；numpy 2.3.2；
scipy 1.18.1（skew/kurtosis）。
