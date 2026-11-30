# 复现说明

## 1. 代码与环境

- 仓库：`/root/autodl-tmp/my_paper_project`（分支 `ch4-rebuild`）
- GPU：NVIDIA GeForce RTX 4080 SUPER（32,760 MiB）
- torch 2.8.0+cu128；transformers 5.19.0；nnsight 0.7.0；scikit-learn 1.9.1；numpy 2.3.2
- HF_HOME=/root/autodl-tmp/hf_cache

本轮新增/修改的脚本：

| 文件 | 用途 |
|---|---|
| `ch4/scripts/46_alt_heads.py` | 新增 `--source bottom|randearly` 与 `--seed` |
| `supplement/_k4_check.py` | K4-1 两项只读复核 |
| `supplement/_t3.py` | T3 六组对比（复用缓存、确定性复算逐查询分数） |
| `supplement/_t1.py` | T1/T7 汇总 TSV |
| `supplement/_t2.py` | T2 测试集 |
| `supplement/_t4.py` | T4 配对差与等价 |
| `supplement/_t5.py` | T5 抑制率口径与负例成分 |
| `supplement/_t6.py` | T6 拷贝 raw |
| `supplement/_t89.py` | T8/T9 |
| `supplement/_t10.py` | T10 |
| `supplement/_t11.py` | T11 |
| `supplement/_t13.py` | T13 |
| `supplement/_t14.py` | T14 |
| `supplement/_t12.py` | T12 汇总（随机方向 200） |

## 2. 命令

```bash
# K4 只读复核
python handoff/supplement/_k4_check.py

# T1：新增两个条件（bottom / randearly）× 2 个注入量
python ch4/scripts/46_alt_heads.py --tag qwen25_7b_inst --source bottom --k 20
python ch4/scripts/46_alt_heads.py --tag qwen25_7b_inst --source randearly --k 20 --seed 2025
# 生成 + 打分（batch 12；--target-norm 71.5 / 136.0）

# T2：3B-Instruct 测试集
python ch4/scripts/30_generate.py --tag llama32_3b_inst --split test --condition rag  --style strict --alpha 4
python ch4/scripts/30_generate.py --tag llama32_3b_inst --split test --condition edit --style strict \
    --heads ch4/results/probes/llama32_3b_inst_k32_heads.json --alpha 4

# T7：8B 七条件 × 两档 + 自然档诊断
bash /tmp/run_t7.sh       # 14 次生成
bash /tmp/run_chain.sh    # 其中含 8B 自然档（alpha=4）5 次

# T12：200 个随机方向（前 20 个沿用旧零分布，seed=7）
bash /tmp/run_t12.sh
```

## 3. 耗时（实测）

| 步骤 | 耗时 |
|---|---|
| T1 新增 4 次生成（Qwen 545 行） | 约 10 min |
| T1 抽查 1 次生成 + 打分 | 约 2.5 min |
| T2 测试集 2 次生成（3,450 行） | 约 23 min |
| T7 14 次生成（8B 545 行） | 约 37 min |
| 8B 自然档 7 次生成（5 条件 + 2 方向对照） | 约 20 min |
| T10 4 次生成（700 行，n9 长度约 2×） | 约 17 min |
| T12 180 次生成（545 行/次） | 8.7 h（12:54–21:38） |
| T3/T8/T9/T13/T14（CPU） | 约 40 min |

## 4. 哪些是新生成、哪些取自已存分数

- **新生成**：T1 的 bottom/randearly（4 次）；T1 抽查（1 次）；T2（2 次）；T7（14 次）；
  8B 自然档（5 次）；T10（4 次）；T12 后 180 个（前 20 个为旧产物，仅重算统计）
- **沿用**：T1 其余 5 条件 × 2 档、T4 的噪声档位与方向对照、T5、T6、T13、T14
- **确定性复算（不改变协议）**：T3 的逐查询测试分数（原 `significance.py` 未保存分数；
  同一缓存 sha256、同一超参、同一 split，复算结果见 `01_protocol.md` §5.3）

## 5. 关键中间产物

- 逐查询测试分数（T3）：`handoff/supplement/_scores/<tag>_test_scores.npz`
- 新头文件：`ch4/results/probes/{qwen25_7b_inst,llama31_8b_inst}_k20_{bottom,randearly,ch3,ch4,rand,...}.json`
- T12 方向文件：`ch4/results/probes/qwen25_7b_inst_k32_rand000..199.json`
- 新生成与打分：`ch4/results/gen/*k20bottom*`、`*k20randearly*`、`*a4nat*`、`*randnull*`、`*t10*`
