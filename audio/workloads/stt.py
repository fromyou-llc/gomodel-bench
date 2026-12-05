"""STT workload: LibriSpeech test-clean, first N utterances in sorted utterance-id order, batch 1.

stt-librispeech-test-clean-first200-b1: utterances 1..200 (sorted ids), 16 kHz mono float32 in memory.
Warm-up: utterances 201..205, untimed. Timed: `repeats` passes (default 3) over the 200 utterances.
RTFx per pass = total audio seconds / total wall seconds (each call: waveform already in memory -> text).
Reported RTFx = median pass. Hypotheses from pass 0 are scored by score_wer.py (Whisper English normaliser, jiwer).
"""
import json, time
from pathlib import Path
import numpy as np, soundfile as sf

DATA = Path(__file__).resolve().parent.parent / "data"


def load_set(n=200, warm=5):
    root = DATA / "LibriSpeech" / "test-clean"
    refs = {}
    for t in sorted(root.glob("*/*/*.trans.txt")):
        for line in t.read_text().splitlines():
            uid, txt = line.split(" ", 1)
            refs[uid] = txt
    ids = sorted(refs)
    items = []
    for uid in ids[: n + warm]:
        spk, ch, _ = uid.split("-")
        p = root / spk / ch / f"{uid}.flac"
        a, sr = sf.read(p, dtype="float32")
        assert sr == 16000
        items.append({"id": uid, "path": str(p), "audio": a, "sr": sr, "ref": refs[uid]})
    return items[:n], items[n:]


def run(ad, cfg, outdir, sampler, quick=False, repeats=None):
    n = cfg.get("utterances", 200)
    timed, warm = load_set(n)
    reps = repeats or cfg.get("repeats", 3)
    if quick:
        timed, reps = timed[:3], 1
    for it in warm:
        ad.transcribe(it)
    passes = []
    hyps = {}
    t0 = time.monotonic()
    for r in range(reps):
        a = time.monotonic(); walls = []
        for it in timed:
            b = time.monotonic()
            h = ad.transcribe(it)
            walls.append(time.monotonic() - b)
            if r == 0:
                hyps[it["id"]] = h
        wall = time.monotonic() - a
        audio = sum(len(it["audio"]) / it["sr"] for it in timed)
        passes.append({"pass": r, "wall_s": wall, "audio_s": audio, "rtfx": audio / wall, "per_utt_wall_s": walls})
    t1 = time.monotonic()
    peak = sampler.peak_mib(t0, t1)
    (outdir / "outputs" / "hyp.json").write_text(json.dumps(hyps, indent=1, ensure_ascii=False))
    (outdir / "outputs" / "ref.json").write_text(json.dumps({it["id"]: it["ref"] for it in timed}, indent=1))
    rtfx = [p["rtfx"] for p in passes]
    extra = {}
    if cfg.get("device") == "cpu":
        extra = {"ram_peak_mib": ad.peak_rss_mib() if hasattr(ad, "peak_rss_mib") else None,
                 "ram_peak_basis": "VmHWM (peak resident set) of the engine process, whole run incl. load",
                 "cpu_threads": cfg.get("threads")}
        peak = None
    return {**extra,
        "workload_id": cfg["workload_id"],
        "passes": passes,
        "audio_s_total": passes[0]["audio_s"],
        "speed": {"value": round(float(np.median(rtfx)), 2), "unit": "RTFx",
                  "label": "Audio seconds per wall second, batch 1, median of 3 passes", "higher_is_better": True},
        "vram_peak_mib": peak, "vram_peak_gib": round(peak / 1024, 3) if peak else None,
        "vram_peak_basis": "device memory.used peak (nvidia-smi 100 ms sampling) during the timed passes, whole GPU",
    }