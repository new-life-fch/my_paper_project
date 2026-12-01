# 01 协议与抽样规则

## 1. 冻结协议

方向 = 训练集正负质心差（单位化）；σ = 训练集沿该方向投影的标准差；K=20；
α 由总注入量匹配反解（α = target_norm / Σσ）；贪心解码、max_new_tokens=32；
prompt 模板与主实验逐字相同；自助法 5,000 次、查询级配对、种子 2025。

## 2. σ 的定义与计算

对每个头 (l,h)：
- v = mean_{y=1}(x) − mean_{y=0}(x)，单位化；
- σ = std_{训练集}(x · v)。

训练集 = `ch4/data/acts/qwen25_7b_inst/train.npz` 与 `labels_train.jsonl` 按 query_id 对齐，
共 **3,492** 行（与 40_probe / 46_alt_heads 的行集一致，未做 l0 过滤）。
自检：用该式复算 `k20_bottom.json` 的 20 个 σ，与文件内值**逐位一致**（max|Δ|=0.0）。

## 3. E1 抽样规则（可第三方复现）

- **AUC 中位数阈值**：`ch4/results/probes/qwen25_7b_inst.json` 的 `auc_matrix`（28×28=784 个头）
  的中位数 = **0.5732**（`np.median`）。
- **E1a（sigma_max_among_high_auc）**：候选池 = {AUC > 0.5732}，共 **392** 个头；
  按 σ **降序**取前 **20**（规则确定，无随机种子）。
- **E1b（sigma_top20）**：全部 784 个头按 σ 降序取前 20（无随机种子）。
- 两者重叠 18/20；不是同一批，均按原样生成与报告。
- 两组的 σ 与方向直接从全头 σ 表取，不重新估计；方向仍为逐头 com。

## 4. E2 抽样规则

- `bottom_heads_8b`：`llama31_8b_inst.json` 的 `ranking` 按 val AUC **升序**取末 20（= 20 个 AUC 最低的头）。
- `random_early_heads_8b`：第 0–6 层（7×32=224 个候选）内随机抽 20，`np.random.default_rng(2025)`。
- 方向与 σ 按同一标准流程逐头估计；α=4（该模型主实验强度，总范数 4×Σσ ≈ 18–19）。

## 5. α 反解与总注入量实测

| 模型 | 条件 | Σσ | 目标范数 | 反解 α |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct | sigma_max_among_high_auc | 117.61 | 71.5 / 136.0 | 0.6080 / 1.1564 |
| Qwen2.5-7B-Instruct | sigma_top20 | 126.73 | 71.5 / 136.0 | 0.5642 / 1.0731 |
| Llama-3.1-8B-Instruct | bottom_heads_8b | 4.803 | α=4（范数 19.21） | 4.0 |
| Llama-3.1-8B-Instruct | random_early_heads_8b | 0.547 | α=4（范数 2.19） | 4.0 |

## 6. 基线文件

`qwen25_7b_inst_val_rag_strict_a0.0.jsonl`（sha256 见 `handoff/supplement/01_protocol.md`）、
`llama31_8b_inst_val_rag_strict_a0.0.jsonl`；545 条可答，query_id 逐条对齐。

## 7. 环境

GPU：RTX 4080 SUPER（32,760 MiB）；torch 2.8.0+cu128；transformers 5.19.0；scikit-learn 1.9.1；
numpy 2.3.2；HF_HOME=/root/autodl-tmp/hf_cache。
