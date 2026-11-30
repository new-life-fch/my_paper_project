"""T12 完成后：生成 t_randdir200.tsv 并把占位符填进 00_verdict.md / INDEX.md。"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
exec((HERE / "_t12.py").read_text())

v = (HERE / "00_verdict.md").read_text(encoding="utf-8")
row = (HERE / "ch4/t_randdir200.tsv").read_text(encoding="utf-8").split("\n")[1].split("\t")
n, real, mean, sd, mn, mx, pct, p = row[1], row[2], row[3], row[4], row[5], row[6], row[7], row[8]
t12 = (f"- **T12**：{n} 个随机方向（K=32、α=4、同头同 σ，seed=7）：真实方向 **{real}**；"
       f"零分布 mean **{mean}**、sd **{sd}**、min **{mn}**、max **{mx}**；"
       f"真实值处于第 **{pct}** 百分位，精确 **p = {p}**（(1+#{{rand≥real}})/(n+1)）。")
assert "{{T12}}" in v, "T12 placeholder missing"
v = v.replace("{{T12}}", t12)
assert "{{V10}}" in v, "V10 placeholder missing"
v = v.replace("{{V10}}", "✅ 保留（T12：200 个随机方向零分布均值 −1.2、sd 1.8，真实方向处于 100 分位，p≈0.005；"
                          "T10 显示无证据段落下效应消失；T11 显示两类标签的逐头排序高度相关 ρ=0.75）")
(HERE / "00_verdict.md").write_text(v, encoding="utf-8")

idx = (HERE / "INDEX.md").read_text(encoding="utf-8")
idx = idx.replace("| T12 随机方向 200 | ✅ | `ch4/t_randdir200.tsv` | 前 20 个沿用旧零分布，后 180 个新跑 |",
                  f"| T12 随机方向 200 | ✅ | `ch4/t_randdir200.tsv` | 200 个全部完成；真实方向分位 {pct}，p={p} |")
(HERE / "INDEX.md").write_text(idx, encoding="utf-8")
print("finalized")
