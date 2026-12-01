# 复现说明

- 仓库：`/root/autodl-tmp/my_paper_project`（分支 `ch4-rebuild`）
- GPU：RTX 4080 SUPER 32,760 MiB；torch 2.8.0+cu128；transformers 5.19.0

## 新生成（6 次，均在 2026-12-01 16:52–17:11）

| 条件 | 生成文件 | 耗时 |
|---|---|---|
| E1a sigma_max_among_high_auc × 71.5 / 136.0 | `qwen25_7b_inst_k20sigmamax_nm{71.5,136.0}_val_edit_strict_a*.jsonl` | 148 s / 次 |
| E1b sigma_top20 × 71.5 / 136.0 | `qwen25_7b_inst_k20sigmatop_nm{71.5,136.0}_val_edit_strict_a*.jsonl` | 148 s / 次 |
| E2 bottom_heads_8b（α=4） | `llama31_8b_inst_k20bottom_a4nat_val_edit_strict_a4.0.jsonl` | 173 s |
| E2 random_early_heads_8b（α=4） | `llama31_8b_inst_k20randearly_a4nat_val_edit_strict_a4.0.jsonl` | 170 s |

## 取自已有分数（未重跑）

- 7 个已有条件 × 2 档（E1 对照、K4、σ–效应表）
- 8B 的 ch4 / ch3 / random 三条件（α=4 自然档）

## 命令

```bash
python handoff/supplement2/_sigma.py      # 全头 σ 与方向
python handoff/supplement2/_e1.py         # E1a/E1b 选头 + 写 heads json
bash /tmp/run_e12.sh                      # 6 次生成 + 打分
python handoff/supplement2/_tables.py     # 三张 TSV + Spearman
```

## 新头文件

`ch4/results/probes/qwen25_7b_inst_k20_sigmamax.json`、`..._k20_sigmatop.json`
（E2 复用已有的 `llama31_8b_inst_k20_bottom.json` / `_k20_randearly.json`）。

## σ 定义自检

用 `_sigma.py` 的公式复算 `k20_bottom.json` 的 20 个 σ，与文件内值逐位一致（max|Δ| = 0.0）；
复算 `k20_ch4.json` 时有 ~0.2 的差异，因为该文件由 40_probe 导出（l0 过滤后的行集），
而其余条件由 46_alt_heads 生成（全行集）。本轮的 σ 排序统一使用**全行集**定义，
以保证与 bottom/rand/early/ch3 等条件同口径。
