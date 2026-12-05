#!/usr/bin/env python3
"""Intelligibility WER% of a TTS result dir: the 20 pass-0 outputs transcribed by one fixed ASR
(Qwen/Qwen3-ASR-1.7B-hf @ bcd2b5b7, Transformers, greedy, language English), Whisper English normaliser on both sides,
corpus WER with jiwer. Run in the qwen3-asr-1.7b venv after the timed runs (it is not part of the timing):
    HF_HUB_OFFLINE=1 /opt/gmb/venvs/qwen3-asr-1.7b/bin/python score_tts_wer.py RESULT_DIR [RESULT_DIR ...]"""
import json, sys
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapters.hfasr import Adapter

HERE = Path(__file__).resolve().parent
cfg = json.loads((HERE / "configs.json").read_text())["qwen3-asr-1.7b"]
asr = Adapter(cfg, Path("/tmp")); asr.load()
import jiwer
from whisper_normalizer.english import EnglishTextNormalizer
norm = EnglishTextNormalizer()
texts = json.loads((HERE / "data" / "harvard_en.json").read_text())["timed"]
for d in map(Path, sys.argv[1:]):
    refs, hyps = [], []
    for i, t in enumerate(texts):
        a, sr = sf.read(d / "outputs" / f"{i:02d}.wav", dtype="float32")
        if a.ndim == 2: a = a.mean(axis=1)
        if sr != 16000:
            import torch, torchaudio
            a = torchaudio.functional.resample(torch.from_numpy(a), sr, 16000).numpy()
        hyps.append(norm(asr.transcribe({"audio": a, "sr": 16000}))); refs.append(norm(t))
    o = jiwer.process_words(refs, [h if h.strip() else "<empty>" for h in hyps])
    n = sum(len(r.split()) for r in refs)
    wer = 100 * (o.substitutions + o.deletions + o.insertions) / n
    res = json.loads((d / "result.json").read_text())
    res["quality"] = {"value": round(wer, 3), "unit": "%", "label": "Intelligibility WER, Qwen3-ASR-1.7B transcripts of the 20 outputs",
                      "higher_is_better": False,
                      "details": {"asr": "Qwen/Qwen3-ASR-1.7B-hf@bcd2b5b7f32b480ab5790554cfa8347f246a14f3, Transformers 5.26.0, greedy, English",
                                  "normaliser": "whisper-normalizer 1.0.1 EnglishTextNormalizer, both sides", "scorer": "jiwer 4.0.0 corpus WER",
                                  "ref_words": n, "hypotheses": hyps}}
    (d / "result.json").write_text(json.dumps(res, indent=2))
    print(d, round(wer, 2))