# 复现说明

## 1. 代码状态

| 项 | 值 |
|---|---|
| 仓库 | `/root/autodl-tmp/my_paper_project` |
| 修复前 commit | `3c047cd` |
| 修复后 commit | `d016ce3`（`fix(ch3): 头级激活改为读 o_proj 输入，旧结果归档`） |
| 改动文件 | `scripts/extract_instruct.py`（1 处语义变更 + 注释） |

diff 原文：

```diff
-                # attention head output (o_proj is nn.Linear -> already [B,S,H])
-                ao = model.model.layers[i].self_attn.o_proj.output
+                # per-head representation = INPUT of o_proj: the heads' outputs
+                # concatenated as [B,S,H*hd]. (o_proj.output is already mixed
+                # across heads and cannot be split back per head.)
+                ao = model.model.layers[i].self_attn.o_proj.input
```

## 2. 环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4080 SUPER（32,760 MiB） |
| torch | 2.8.0+cu128 |
| transformers | 5.19.0 |
| nnsight | 0.7.0 |
| scikit-learn | 1.9.1 |
| numpy / scipy | 2.3.2 / 1.18.1 |
| Python | 3.12.3 |
| HF_HOME | `/root/autodl-tmp/hf_cache` |

## 3. 命令

```bash
# 1) 重抽 13 个 instruct 缓存（读 o_proj.input）
bash handoff/ch3_headfix/run_extract_all.sh

# 2) 统计（significance / aggregate / capacity / internals）
bash handoff/ch3_headfix/run_analysis_all.sh

# 3) 表格数据、桥接、第四章靶点重跑、图、TSV
bash handoff/ch3_headfix/run_pipeline.sh
```

日志：
- 抽取：`_logs/extract_all.clean.log`（每模型 START/END）、`_logs/driver.log`（每模型 START/END 时间戳）
- 统计：`_logs/analysis.log`
- 总流水：`_logs/pipeline.log`

## 4. 耗时（实测）

| 步骤 | 耗时 |
|---|---|
| 单个 3B 缓存（7,456 条） | 约 8–9 min |
| 单个 7B/8B 缓存 | 约 11–15 min |
| 13 个缓存合计 | 138.7 min（13 个缓存，实测 START/END 时间戳） |
| significance（9 个 tag） | 约 42 min（9 个 tag，22:10–22:52） |
| capacity control（8 模型） | 约 85 min（8 个模型，22:56–00:21） |
| 逐头 AUC 表（8 模型） | 约 21 min（8 个模型，00:47–01:08） |

## 5. 新缓存与校验和

| 缓存 | sha256(attn_test.pt) |
|---|---|
| llama32_3b | d55a5bdbdf3ef6d618a2017059438d59df150a90a452eba100d52b10e617e4cb |
| llama32_3b_instruct | 9ba4c9a34c453cd5567503891cf867102e4d7831226426c8deed7e4363f0ebf1 |
| llama31_8b | f0421c4d62bb5fd1d268ba1366dac0f677775ecbd677c74cabdd34fdc300952c |
| llama31_8b_instruct | 9687e9c34533789390fd38f3ae8aa205bcf3b37138b595c6c833d3847af13740 |
| mistral_7b | 76cb97ef36ebdd5162e3a1f3cd8da15268b7c855ebaca844cd36699b57fb29b9 |
| mistral_7b_instruct | 55d6e98cad96bfd14813e8aa01e6cd474c815e3a67c2fe21f011a4cd499318a4 |
| qwen25_7b | da34868083791fd10eea40e2dec20c77fe88b828b8e19f0f0d1ca2c271fdfedc |
| qwen25_7b_instruct | 23e77814612d90f3ca116a3b586ce4c9e55b0d3782f5b6c421b80026e00738c7 |
| llama32_3b_fiqa_bm25 | 7ac4ec1170312c38e16deb5577549cfd1aecbfe5109c2c23b51508d07a48a7a4 |
| llama32_3b_terse | c05c409a847dc06c2c36b22b318fef0dc0f92fe767c145d9ac1b4b232ac38a79 |
| llama32_3b_verbose | 790b521bd965090ae6c8e789b11d63c8dc6888ca27a224b7d8e771ae60f9f614 |
| qwen25_7b_terse | b21223794f395e006d89ebf787bbef62d5894a9babc1368ab6daf8a08b2b5293 |
| qwen25_7b_verbose | 1016ea5bc28c8a0120008241783f1d982ab1b6f7c4ff5456688d842c3c25f60e |

## 6. 身份验证（新缓存）

`_scripts/verify_new_cache.py --tag llama32_3b`：

```
L0:  max|z-in|=0.000e+00  max|z-out|=3.455e-01  rel(recon_z)=2.225e-04
L10: max|z-in|=0.000e+00  max|z-out|=1.243e+00  rel(recon_z)=2.053e-04
L20: max|z-in|=0.000e+00  max|z-out|=1.810e+00  rel(recon_z)=2.136e-04
L27: max|z-in|=0.000e+00  max|z-out|=6.469e+00  rel(recon_z)=1.911e-04
```

即：缓存与 `o_proj.input.view(H,128)` 逐位相等；用 `W_o` 列块重建 `o_proj` 输出的
相对误差 2e-4（fp16 舍入量级），与第四章 `o_proj.input` 缓存的 4e-4 ~ 1e-2 同量级。
