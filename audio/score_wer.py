#!/usr/bin/env python3
"""WER% for an STT result dir: Whisper English text normaliser (whisper-normalizer 1.0.1) on both sides, then jiwer 4.0.0.
Corpus WER = total word errors / total reference words over the timed utterances (pass 0 hypotheses).
Usage: python score_wer.py RESULT_DIR   (updates RESULT_DIR/result.json "quality")"""
import json, sys
from pathlib import Path
import jiwer
from whisper_normalizer.english import EnglishTextNormalizer

d = Path(sys.argv[1])
hyp = json.loads((d / "outputs" / "hyp.json").read_text())
ref = json.loads((d / "outputs" / "ref.json").read_text())
norm = EnglishTextNormalizer()
ids = sorted(ref)
R = [norm(ref[i]) for i in ids]
H = [norm(hyp.get(i, "")) for i in ids]
pairs = [(r, h) for r, h in zip(R, H) if r.strip()]
o = jiwer.process_words([r for r, _ in pairs], [h if h.strip() else "<empty>" for _, h in pairs])
wer = 100 * (o.substitutions + o.deletions + o.insertions) / sum(len(r.split()) for r, _ in pairs)
res = json.loads((d / "result.json").read_text())
res["quality"] = {"value": round(wer, 3), "unit": "%", "label": "WER on the 200 utterances (Whisper English normaliser)",
                  "higher_is_better": False,
                  "details": {"normaliser": "whisper-normalizer 1.0.1 EnglishTextNormalizer, both sides", "scorer": "jiwer 4.0.0 corpus WER",
                              "substitutions": o.substitutions, "deletions": o.deletions, "insertions": o.insertions,
                              "ref_words": sum(len(r.split()) for r, _ in pairs), "utterances": len(pairs)}}
(d / "result.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res["quality"], indent=1))