#!/usr/bin/env python3
"""Builds tasks/subsets.json: the fixed item lists of the gomodel LLM quality suite (run once; the output is committed).

Selection is reproducible: datasets at pinned revisions, Python's random.Random(SEED).sample over eligible
indices, sorted. MMLU-Pro is stratified (same count per category) and only takes items whose user prompt
is <= MAX_PROMPT_CHARS characters, so every prompt plus the 7168-token answer budget fits an 8192-token
context in every tokenizer we run. Each entry also stores a sha256 of the item text so a changed dataset is caught.
"""
import hashlib, json, os, random
from datasets import load_dataset

SEED = 20261205
N_GSM8K, N_IFEVAL, N_MMLU_PRO_PER_CAT = 150, 150, 10
MAX_PROMPT_CHARS = 2800
REV = {
    "madrylab/gsm8k-platinum": "e762492455a1cf7967de89f05b6bef72fc713b66",
    "google/IFEval": "966cd89545d6b6acfd7638bc708b98261ca58e84",
    "TIGER-Lab/MMLU-Pro": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
}
HERE = os.path.dirname(os.path.abspath(__file__))
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()[:16]

out = {"seed": SEED, "max_prompt_chars_mmlu_pro": MAX_PROMPT_CHARS, "revisions": REV}

g = load_dataset("madrylab/gsm8k-platinum", "main", split="test", revision=REV["madrylab/gsm8k-platinum"])
idx = sorted(random.Random(SEED).sample(range(len(g)), N_GSM8K))
out["gsm8k_platinum"] = {"split": "test", "n_total": len(g), "indices": idx, "sha": [sha(g[i]["question"]) for i in idx]}

f = load_dataset("google/IFEval", split="train", revision=REV["google/IFEval"])
idx = sorted(random.Random(SEED).sample(range(len(f)), N_IFEVAL))
out["ifeval"] = {"split": "train", "n_total": len(f), "indices": idx, "sha": [sha(f[i]["prompt"]) for i in idx],
                 "max_prompt_chars": max(len(f[i]["prompt"]) for i in idx)}

m = load_dataset("TIGER-Lab/MMLU-Pro", split="test", revision=REV["TIGER-Lab/MMLU-Pro"])
import sys
sys.path.insert(0, os.path.join(HERE, "tasks"))
from gmq_utils import mmlu_pro_prompt  # noqa: E402
cats = sorted(set(m["category"]))
idx = []
for c in cats:
    elig = [i for i, (cat, q, opts) in enumerate(zip(m["category"], m["question"], m["options"]))
            if cat == c and len(mmlu_pro_prompt({"category": cat, "question": q, "options": opts})) <= MAX_PROMPT_CHARS]
    idx += random.Random(f"{SEED}-{c}").sample(elig, N_MMLU_PRO_PER_CAT)
idx.sort()
out["mmlu_pro"] = {"split": "test", "n_total": len(m), "categories": cats, "per_category": N_MMLU_PRO_PER_CAT, "indices": idx,
                   "sha": [sha(m[i]["question"]) for i in idx]}
with open(os.path.join(HERE, "tasks", "subsets.json"), "w") as fh:
    json.dump(out, fh, indent=1)
print("ok", {k: len(v["indices"]) for k, v in out.items() if isinstance(v, dict) and "indices" in v})