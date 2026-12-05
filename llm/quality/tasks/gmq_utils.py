"""Helpers for the gomodel LLM quality suite tasks (lm-evaluation-harness 0.4.13, --include_path llm/quality/tasks)."""
import hashlib
import json
import os
import re

_HERE = os.path.dirname(os.path.abspath(__file__))
_CHOICES = "ABCDEFGHIJ"


def _subsets():
    with open(os.path.join(_HERE, "subsets.json")) as f:
        return json.load(f)


def _select(dataset, key, field):
    s = _subsets()[key]
    if len(dataset) != s["n_total"]:
        raise ValueError(f"{key}: dataset has {len(dataset)} rows, subsets.json expects {s['n_total']}")
    ds = dataset.select(s["indices"])
    for row, h in zip(ds, s["sha"]):
        if hashlib.sha256(row[field].encode()).hexdigest()[:16] != h:
            raise ValueError(f"{key}: item text differs from subsets.json (wrong dataset revision?)")
    return ds


def gsm8k_docs(dataset):
    return _select(dataset, "gsm8k_platinum", "question")


def ifeval_docs(dataset):
    return _select(dataset, "ifeval", "prompt")


def mmlu_pro_docs(dataset):
    return _select(dataset, "mmlu_pro", "question")


def mmlu_pro_prompt(doc):
    """lm-eval's MMLU-Pro 0-shot chain-of-thought prompt (task description + utils.format_cot_example), as one user message."""
    p = (f"The following are multiple choice questions (with answers) about {doc['category']}. Think step by step and then "
         "finish your answer with \"the answer is (X)\" where X is the correct letter choice.\n")
    p += "Question:\n" + doc["question"] + "\nOptions:\n"
    for i, opt in enumerate(doc["options"][: len(_CHOICES)]):
        p += f"{_CHOICES[i]}. {opt.strip()}\n"
    return p + "Answer: Let's think step by step."


def ifeval_process_results(doc, results):
    from lm_eval.tasks.ifeval import utils as ifeval_utils
    return ifeval_utils.process_results(doc, results)


def ifeval_agg_inst_level_acc(items):
    from lm_eval.tasks.ifeval import utils as ifeval_utils
    return ifeval_utils.agg_inst_level_acc(items)

def mmlu_pro_extract(text):
    """MMLU-Pro's own answer extraction (TIGER-Lab/MMLU-Pro evaluate_from_api.py: extract_answer -> extract_again ->
    extract_final), applied after removing markdown bold/italic asterisks; the "Answer:" fallback also accepts "(X)"."""
    text = (text or "").replace("*", "")
    m = re.search(r"answer is \(?([A-J])\)?", text)
    if m:
        return m.group(1)
    m = re.search(r".*[aA]nswer:\s*\(?([A-J])\)?", text)
    if m:
        return m.group(1)
    m = re.search(r"\b[A-J]\b(?!.*\b[A-J]\b)", text, re.DOTALL)
    return m.group(0) if m else None


def mmlu_pro_process_results(doc, results):
    pred = mmlu_pro_extract(results[0])
    return {"exact_match": float(pred is not None and pred == doc["answer"])}


_NUM = re.compile(r"-?[0-9][0-9,]*(?:\.[0-9]+)?|-?\.[0-9]+")


def _to_float(s):
    try:
        return float(s.replace(",", ""))
    except (AttributeError, ValueError):
        return None


def gsm8k_extract(text):
    """The number after the last 'The final answer is', else the last number in the answer (markdown, $ and commas ignored)."""
    t = (text or "").replace("*", "").replace("\\$", "$")
    m = re.findall(r"final answer is[^0-9\-.]*(-?[0-9][0-9,]*(?:\.[0-9]+)?)", t, flags=re.IGNORECASE)
    if m:
        return m[-1]
    nums = _NUM.findall(t)
    return nums[-1] if nums else None


def gsm8k_process_results(doc, results):
    pred = _to_float(gsm8k_extract(results[0]))
    target = _to_float(doc["answer"].split("####")[-1].strip())
    return {"exact_match": float(pred is not None and target is not None and abs(pred - target) < 1e-6)}
