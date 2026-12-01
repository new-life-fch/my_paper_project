# 复现说明

- 仓库：`/root/autodl-tmp/my_paper_project`（分支 `ch4-rebuild`）
- GPU：RTX 4080 SUPER 32,760 MiB；torch 2.8.0+cu128；transformers 5.19.0

## 新生成（4 次，2026-12-01 17:57–18:09）

| 条件 | 生成文件 | 耗时 |
|---|---|---|
| deep_sigma_matched × 71.5 / 136.0 | `qwen25_7b_inst_k20deep_sigma_matched_nm{71.5,136.0}_val_edit_strict_a1.7854/3.3952.jsonl` | 151 s / 次 |
| mixed_sigma_matched_disjoint × 71.5 / 136.0 | `qwen25_7b_inst_k20mixed_sigma_matched_disjoint_nm{71.5,136.0}_val_edit_strict_a3.8128/7.2524.jsonl` | ~155 s / 次 |

## 取自已有分数（未重跑）

- E3a 的五对：bottom / E1a / E1b / ch4 的已有生成与打分
- E3c 的 9 个条件（7 已有 + E1a/E1b）

## 命令

```bash
python handoff/supplement3/_e3b.py         # 两个条件的选头 + 写 heads json
bash /tmp/run_e3b.sh                       # 4 次生成 + 打分
python handoff/supplement3/_e3a.py         # 配对差值（含补充的 bottom−A/B）
python handoff/supplement3/_e3b_tables.py  # t_layer_ctrl
python handoff/supplement3/_e3c.py         # t_sigma_groups
```

## 新头文件

`ch4/results/probes/qwen25_7b_inst_k20_deep_sigma_matched.json`、
`ch4/results/probes/qwen25_7b_inst_k20_mixed_sigma_matched_disjoint.json`
