# 复现说明

- 仓库：`/root/autodl-tmp/my_paper_project`（分支 `ch4-rebuild`）
- GPU：RTX 4080 SUPER 32,760 MiB；torch 2.8.0+cu128；transformers 5.19.0

## 新生成（4 次，2026-12-01 18:36–18:47）

| 条件 | 生成文件 | 耗时 |
|---|---|---|
| deep_concentrated × 71.5 / 136.0 | `qwen25_7b_inst_k20deep_concentrated_nm{71.5,136.0}_val_edit_strict_a1.7243/3.2798.jsonl` | ~150 s / 次 |
| cross_concentrated × 71.5 / 136.0 | `qwen25_7b_inst_k20cross_concentrated_nm{71.5,136.0}_val_edit_strict_a1.8038/3.4310.jsonl` | ~145 s / 次 |

## 取自已有分数（未重跑）

- E3b-A（deep_sigma_matched）、bottom、E1a/E1b、ch4、ch3、random、early、mixed 的已有生成与打分

## 命令

```bash
python handoff/supplement4/_scan.py        # 8 模型逐层 σ 扫描
python handoff/supplement4/_e4.py          # E4a/E4b 选头 + 写 heads json
bash /tmp/run_e4.sh                        # 4 次生成 + 打分
python handoff/supplement4/_e4d.py         # 集中度指标 + σ–层相关
python handoff/supplement4/_e4_tables.py   # t_concentrated + t_paired_2x2
```

## 新头文件

`ch4/results/probes/qwen25_7b_inst_k20_deep_concentrated.json`、
`..._k20_cross_concentrated.json`（含 profile_target=T）。
