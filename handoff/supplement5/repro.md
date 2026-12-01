# 复现说明

- 仓库：`/root/autodl-tmp/my_paper_project`（分支 `ch4-rebuild`）
- GPU：RTX 4080 SUPER 32,760 MiB

## 新生成（2 次，2026-12-01 19:27–19:34）

| 条件 | 生成文件 | α | 耗时 |
|---|---|---|---|
| rank21_40 @71.5 | `qwen25_7b_inst_k20rank21_40_nm71.5_val_edit_strict_a35.1053.jsonl` | 35.1053 | 149 s |
| rank21_40 @136.0 | `qwen25_7b_inst_k20rank21_40_nm136.0_val_edit_strict_a66.7738.jsonl` | 66.7738 | ~150 s |

## 零生成

- E5a：逐头 cos / d′ / Sarle（只读 acts 与 labels）
- 配对与汇总：只读已有打分

## 命令

```bash
python handoff/supplement5/_e5a.py       # 逐头方向质量（9 条件）
python handoff/supplement5/_e5_tables.py # t_rank21 / t_paired_rank21 / 条件级相关
bash /tmp/run_e5.sh                      # rank21_40 两次生成
```

## 新头文件

`ch4/results/probes/qwen25_7b_inst_k20_rank21_40.json`（备用 `_rank41_60.json` 已生成但未使用）。
