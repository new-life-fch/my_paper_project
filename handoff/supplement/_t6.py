"""T6：把重算版溯源 JSON 原样拷入 raw/（零计算、不改内容）。"""
import shutil
from pathlib import Path

ROOT = Path("/root/autodl-tmp/my_paper_project")
SRC = ROOT / "ch3/results"
DST = ROOT / "handoff/supplement/raw"
DST.mkdir(parents=True, exist_ok=True)
pats = ["significance_*_q1500.json", "significance_summary_q1500.json",
        "capacity_control_*_q1500.json", "internals_vs_output_*_q1500.json"]
n = 0
for pat in pats:
    for f in sorted(SRC.glob(pat)):
        shutil.copy2(f, DST / f.name)
        n += 1
print("copied", n)
for f in sorted(DST.iterdir()):
    print(" ", f.name, f.stat().st_size)
