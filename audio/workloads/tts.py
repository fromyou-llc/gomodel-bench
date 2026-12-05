"""TTS workload: fixed English sentence set, batch 1, one utterance at a time.

tts-en-harvard20-b1: Harvard sentences lists 1-2 (IEEE 1969, public domain), 20 sentences.
Warm-up: 2 untimed sentences (list 3). Timed: `repeats` passes (default 3) over the 20 sentences.
RTF per utterance = wall seconds from the call to the whole waveform in host memory / seconds of audio returned.
Reported RTF = median over all timed utterances. Streaming engines: a separate pass of the 20 sentences
through the engine's streaming API; TTFA = call -> first non-empty audio chunk, median.
Peak VRAM = highest device memory.used sampled (100 ms) during the timed passes.
"""
import json, time
from pathlib import Path
import numpy as np, soundfile as sf

DATA = Path(__file__).resolve().parent.parent / "data"


def sentences():
    d = json.loads((DATA / "harvard_en.json").read_text())
    return d["timed"], d["warmup"]


def run(ad, cfg, outdir, sampler, quick=False, repeats=None):
    timed, warm = sentences()
    reps = repeats or cfg.get("repeats", 3)
    if quick:
        timed, reps = timed[:2], 1
    for s in warm:
        ad.synth(s)
    per = []
    t0 = time.monotonic()
    for r in range(reps):
        for i, s in enumerate(timed):
            a = time.monotonic()
            audio, sr = ad.synth(s)
            wall = time.monotonic() - a
            audio = np.asarray(audio, dtype=np.float32).reshape(-1) if np.asarray(audio).ndim == 1 else np.asarray(audio, dtype=np.float32)
            dur = (audio.shape[0] if audio.ndim == 1 else audio.shape[-1] if audio.shape[0] <= 2 else audio.shape[0]) / sr
            per.append({"pass": r, "i": i, "wall_s": wall, "audio_s": dur, "rtf": wall / dur if dur else None, "sr": sr})
            if r == 0:
                sf.write(outdir / "outputs" / f"{i:02d}.wav", audio.T if audio.ndim == 2 and audio.shape[0] <= 2 else audio, sr)
    t1 = time.monotonic()
    peak = sampler.peak_mib(t0, t1)
    rtfs = [p["rtf"] for p in per if p["rtf"]]
    out = {
        "workload_id": cfg["workload_id"],
        "per_utterance": per,
        "speed": {"value": round(float(np.median(rtfs)), 4), "unit": "RTF",
                  "label": "Warm median wall seconds per audio second, one sentence at a time", "higher_is_better": False},
        "rtf_total": sum(p["wall_s"] for p in per) / sum(p["audio_s"] for p in per),
        "rtf_p90": float(np.percentile(rtfs, 90)),
        "audio_s_total_pass0": sum(p["audio_s"] for p in per if p["pass"] == 0),
        "vram_peak_mib": peak, "vram_peak_gib": round(peak / 1024, 3) if peak else None,
        "vram_peak_basis": "device memory.used peak (nvidia-smi 100 ms sampling) during the timed non-streaming passes, whole GPU",
    }
    if hasattr(ad, "stream"):
        tt = []
        t2 = time.monotonic()
        for i, s in enumerate(timed):
            a = time.monotonic(); first = None; n = 0
            for chunk in ad.stream(s):
                if first is None and chunk is not None and len(chunk) > 0:
                    first = time.monotonic() - a
                n += 1
            tt.append({"i": i, "ttfa_ms": first * 1000 if first else None, "total_s": time.monotonic() - a, "chunks": n})
        t3 = time.monotonic()
        v = [x["ttfa_ms"] for x in tt if x["ttfa_ms"]]
        out["stream_per_utterance"] = tt
        out["ttfa_ms_median"] = round(float(np.median(v)), 1) if v else None
        out["ttfa_basis"] = cfg.get("ttfa_basis", "call to the engine's streaming API -> first non-empty audio chunk in host memory, warm, batch 1, median of the 20 sentences")
        sp = sampler.peak_mib(t2, t3)
        out["vram_peak_stream_gib"] = round(sp / 1024, 3) if sp else None
    return out