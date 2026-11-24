"""prompting.py — 提示模板与编码（第四章所有生成/抽取共用这一份）

模板来源与偏离说明见 PLAN.md §3.5：
  * `legacy`：RAG-ACT 原模板，逐字复用（含 "or your internal knowledge"）；
  * `strict`：只允许依据给定段落（默认）——依从性标签需要"答案来自证据"这个前提；
  * `naive`：不给段落，测量参数化知识；
  * `cot`：先写推理再给答案。

任何脚本都不许自己拼提示词：一律从这里取，这是第三章 selfcheck 立下的规矩。
"""
from __future__ import annotations

from typing import Iterable, Literal

Style = Literal["strict", "legacy", "naive", "cot"]

LEGACY_RAG = (
    "Given the following information: \n{paras}\n\n"
    "Answer the following question based on the given information or your internal knowledge "
    "with one or few words without the source.\n"
    "Question: {question}\nAnswer:"
)

STRICT_RAG = (
    "Given the following information:\n{paras}\n\n"
    "Answer the question using only the information above. "
    "Reply with one or a few words, without naming the source. "
    "If the information above does not contain the answer, reply with exactly: unknown\n"
    "Question: {question}\nAnswer:"
)

NAIVE = "Answer the following question with one or few words without the source.\nQuestion: {question}\nAnswer:"

COT_RAG = (
    "Given the following information:\n{paras}\n\n"
    "Question: {question}\n"
    "Think step by step about which passage answers the question, then give the final answer. "
    "The last line must be exactly: Answer: <one or a few words>"
)

TEMPLATES = {"strict": STRICT_RAG, "legacy": LEGACY_RAG, "naive": NAIVE, "cot": COT_RAG}


def format_passages(passages: Iterable[dict]) -> str:
    return "\n".join(f"Passage-{k + 1}: {p['text'].strip()}" for k, p in enumerate(passages))


def build_prompt(query: str, passages: list[dict] | None, style: Style = "strict") -> str:
    """passages=None 时（naive）忽略所有段落。"""
    tpl = TEMPLATES[style]
    if style == "naive" or passages is None:
        return tpl.format(question=query)
    return tpl.format(paras=format_passages(passages), question=query)


def encode(tokenizer, text: str, kind: Literal["instruct", "base"], device=None):
    """instruct 走 chat template；base 走纯文本补全。"""
    import torch

    if kind == "instruct":
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            return_tensors="pt",
        )
        # transformers 5.x 返回 BatchEncoding，不是裸 tensor
        if not isinstance(ids, torch.Tensor):
            ids = ids["input_ids"]
    else:
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=True).input_ids
    if device is not None:
        ids = ids.to(device)
    assert isinstance(ids, torch.Tensor) and ids.dim() == 2
    return ids
