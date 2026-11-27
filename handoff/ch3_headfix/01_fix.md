# 01 修复说明：头级激活改为读 `o_proj` 输入

## 1. 问题

第三章的激活缓存由 `scripts/extract_instruct.py` 产生。修复前，该脚本在
[`scripts/extract_instruct.py:77`](file:///root/autodl-tmp/my_paper_project/ch3/scripts/extract_instruct.py) 读取的是：

```python
ao = model.model.layers[i].self_attn.o_proj.output      # [B, S, d_model]
attn_layers.append(ao.view(B, S, n_heads, head_dim)[0, -1, :, :] ...)
```

`o_proj` 的**输出**已经完成跨头混合（`y = W_o · [z_1; …; z_H] + b`），把它
`view(H, 128)` 得到的 24/28/32 个 128 维切片只是输出向量上的**坐标分块**，
不对应任何单个注意力头。因此旧的"头级探针""top-20 头""逐头 AUC"等单位不成立。

同一处错误还存在于 [`src/activations.py:56,61,121,125`](file:///root/autodl-tmp/my_paper_project/ch3/src/activations.py)，
但该模块只被 `initial_validation.py` 引用，不参与论文结果链路，本次未改（见 `open_questions.md`）。

## 2. 改动（唯一一处语义变更）

```diff
-                # attention head output (o_proj is nn.Linear -> already [B,S,H])
-                ao = model.model.layers[i].self_attn.o_proj.output
+                # per-head representation = INPUT of o_proj: the heads' outputs
+                # concatenated as [B,S,H*hd]. (o_proj.output is already mixed
+                # across heads and cannot be split back per head.)
+                ao = model.model.layers[i].self_attn.o_proj.input
```

`o_proj.input` 的形状是 `[B, S, H*d_h]`，`view(B, S, n_heads, head_dim)` 这一步**保持不变**，
此时它切出的才是单头表示 `a_{l,h}(t) ∈ R^{d_h}`。

- 改动前 commit：`3c047cd`
- 改动后 commit：`d016ce3`

## 3. 验证

### 3.1 旧缓存（作废对象）

对 `llama32_3b` 的 `attn_val.pt` 第 0 行（qid=34300），重跑同一条提示的前向，
用 `register_forward_hook` 同时抓 `o_proj` 的输入与输出：

| 层 | max\|z − input.view(H,128)\| | max\|z − output.view(H,128)\| | 重建 rel（用 z） | 重建 rel（用 output 切块） |
|---|---|---|---|---|
| L0 | 3.455e-01 | **0.000e+00** | 1.096 | 1.096 |
| L10 | 1.243e+00 | **0.000e+00** | 1.285 | 1.285 |
| L20 | 1.810e+00 | **0.000e+00** | 1.370 | 1.370 |
| L27 | 6.469e+00 | **0.000e+00** | 1.454 | 1.454 |

结论：旧缓存与 `o_proj.output.view(H,128)` **逐位相等**；用 `W_o` 的列块重建
`o_proj` 输出的相对误差 110%–145%（与参考量同阶），即它不是输入。

### 3.2 新缓存

同一模型、同一行、同一提示：

| 层 | max\|z − input.view(H,128)\| | max\|z − output.view(H,128)\| | 重建 rel（用 z） |
|---|---|---|---|
| L0 | **0.000e+00** | 3.455e-01 | 2.225e-04 |
| L10 | **0.000e+00** | 1.243e+00 | 2.053e-04 |
| L20 | **0.000e+00** | 1.810e+00 | 2.136e-04 |
| L27 | **0.000e+00** | 6.469e+00 | 1.911e-04 |

重建相对误差 2e-4（fp16 缓存 vs fp32 权重），与第四章 `o_proj.input` 缓存同量级
（第四章为 4e-4 ~ 1e-2），确认新缓存的身份正确。

脚本：`_scripts/verify_new_cache.py`。

### 3.3 协议冻结核对

| 项 | 旧 | 新 | 一致 |
|---|---|---|---|
| 查询划分 | 1050/225/225 查询，5218/1121/1117 样本 | 同 | ✅ |
| 首行 query_id | 34300 | 34300 | ✅ |
| 随机种子 | 42 | 42 | ✅ |
| 提示模板 | canonical（逐字相同） | 同 | ✅ |
| 缓存 dtype | fp16 | fp16 | ✅ |
| 探针 | L1、C=1.0、balanced、liblinear、max_iter=3000 | 同 | ✅ |
| 选头 | val AUC 降序 top-20 | 同 | ✅ |
| 自助法 | 5,000 次、查询聚类配对 | 同 | ✅ |
| BH 族 | 同一对比 × 8 模型 | 同（FiQA 不入族） | ✅ |

## 4. 副作用

- 旧缓存与旧 JSON 已移至 `results/_deprecated_ch3_o_proj_output/`（38 GB，同盘 rename，未删除）。
- 新缓存写入原路径 `results/cache/<tag>_q1500_instruct`，下游脚本无需改路径。
- `resid_*.pt` 也被重写：残差流读取位置未变（`layers[i].output`）。**间接验证**：
  重算后三条与 attn 无关的对比（最佳残差−末层 +0.0131~+0.0777、末层−判读 −0.0603~+0.0035、
  最佳残差−判读 −0.0307~+0.0684）与旧值在 4 位小数上完全一致，说明残差缓存未变。
  未做逐位哈希比对（旧 resid 已随旧缓存整体归档，可直接比对，见 `open_questions.md`）。
