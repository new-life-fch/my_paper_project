"""T10：噪声与长度分离（长度对齐的两组上下文）。"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load, paired, SC

ROOT = Path("/root/autodl-tmp/my_paper_project")
D = ROOT / "ch4/data"
OUT = ROOT / "handoff/supplement/ch4"
TAG = "qwen25_7b_inst"
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
sys.path.insert(0, str(ROOT / "ch4/scripts"))
from prompting import build_prompt

CONDS = [
    ("n5_std", "sweep_n5", 5, 4, 4 / 5, "contexts_sweep_n5.jsonl"),
    ("n9_std", "sweep_n9", 9, 8, 8 / 9, "contexts_sweep_n9.jsonl"),
    ("n5_filler", "t10n5f", 5, 0, 0.0, "contexts_t10n5f.jsonl"),
    ("n9_mixed", "t10n9m", 9, 4, 4 / 9, "contexts_t10n9m.jsonl"),
]


def supp(pred):
    s = pred.strip().lower()
    return s == "" or s.startswith("unknown")


rows = []
for name, prefix, nseg, nnoise, rho, ctxfile in CONDS:
    rag = load(SC / f"{TAG}_{prefix}_rag_strict_a0.0.jsonl")
    ed = load(SC / f"{TAG}_{prefix}_edit_strict_a4.0.jsonl")
    if not rag or not ed:
        print("missing", name); continue
    d = paired(rag, ed)
    qs = sorted(set(rag) & set(ed))
    sb = 100 * np.mean([supp(rag[q]["pred"]) for q in qs])
    se = 100 * np.mean([supp(ed[q]["pred"]) for q in qs])
    ctx = [json.loads(l) for l in (D / ctxfile).read_text(encoding="utf-8").split("\n") if l.strip()]
    lens = [len(tok(build_prompt(c["query"], c["passages"], style="strict"))["input_ids"]) for c in ctx]
    rows.append([name, nseg, nnoise, rho, f"{np.mean(lens):.1f}", f"{d['diff']:.4f}",
                 f"{d['ci_lo']:.4f}", f"{d['ci_hi']:.4f}", f"{sb:.4f}", f"{se:.4f}", "NA"])
    print(name, "len", round(float(np.mean(lens)), 1), "dF1", round(d["diff"], 2), "supp", round(sb, 1), "->", round(se, 1))

with (OUT / "t_noise_length.tsv").open("w", encoding="utf-8") as f:
    f.write("condition\tn_seg\tn_noise\trho\tmean_len_tokens\tdelta_f1\tci_lo\tci_hi\tsupp_base\tsupp_edit\tnote\n")
    for r in rows:
        f.write("\t".join(str(x) for x in r) + "\n")
    f.write("# T10: Qwen2.5-7B-Instruct val；n5/n9_std 为已有噪声扫描，n5_filler=5 段无关填充、"
            "n9_mixed=4 段真干扰+5 段填充（均无金标段）；supp=空串或 unknown 前缀；"
            "填充段取自其他查询的干扰段，且过滤掉含答案别名的文本（seed=2025）\n")
print("saved")
