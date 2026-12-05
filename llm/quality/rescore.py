#!/usr/bin/env python3
"""Re-scores a finished run with the current tasks/gmq_utils.py scoring (GSM8K-Platinum and MMLU-Pro v1.1) from its
samples.jsonl (the raw answers lm-eval saved) and updates quality.json. No model calls.
Used for runs that started before v1.1, which scored with lm-eval's string-match filters: GSM8K counted '$27.00' vs 27
as wrong and MMLU-Pro missed markdown answers like '**Answer: (G)**'.
Usage: python3 llm/quality/rescore.py <results/<config>/<stamp>-<host>> [...]"""
import json, math, os, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "tasks"))
import gmq_utils  # noqa: E402

SCORERS = {"gmq_gsm8k_platinum": gmq_utils.gsm8k_process_results, "gmq_mmlu_pro": gmq_utils.mmlu_pro_process_results}

for outdir in sys.argv[1:]:
    qpath = os.path.join(outdir, "quality.json")
    q = json.load(open(qpath))
    rows = [json.loads(l) for l in open(os.path.join(outdir, "samples.jsonl"))]
    for task, fn in SCORERS.items():
        docs = {}
        for r in rows:
            if r["task"] == task:
                docs.setdefault(r["doc_id"], r)  # older runs logged one row per lm-eval filter; the raw answer is the same
        if not docs or task not in q["quality"]["tasks"]:
            continue
        scores = [fn(r["doc"], [r["resps"][0][0]])["exact_match"] for r in docs.values()]
        acc = statistics.mean(scores)
        t = q["quality"]["tasks"][task]
        t.setdefault("rescored_from", {"metric": t["metric"], "score_pct": t["score_pct"]})
        t["metric"] = "exact_match,none"
        t["n"] = len(scores)
        t["score_pct"] = round(100 * acc, 2)
        t["stderr_pct"] = round(100 * math.sqrt(acc * (1 - acc) / (len(scores) - 1)), 2)
        t["rescored_with"] = "llm/quality/rescore.py (v1.1 scoring applied to the saved answers)"
        print(outdir, task, t["rescored_from"]["score_pct"], "->", t["score_pct"])
    ts = q["quality"]["tasks"]
    if len(ts) == 3:
        q["quality"]["overall_pct"] = round(statistics.mean(v["score_pct"] for v in ts.values()), 2)
    json.dump(q, open(qpath, "w"), indent=1)
    print(outdir, "overall", q["quality"]["overall_pct"])