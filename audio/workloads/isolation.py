"""Voice isolation workload: the publisher's demo clips at a pinned commit, offline mode, one file at a time.

voice-isolation-48k-offline-demo: every demo/examples/*.wav of inworld-ai/voice-isolator (commit in configs.json),
loaded to memory. Warm-up: one untimed pass. Timed: `repeats` passes (default 3).
RTFx per pass = total input audio seconds / total wall seconds (waveform in memory -> isolated waveform in memory).
"""
import time
from pathlib import Path
import numpy as np, soundfile as sf

DATA = Path(__file__).resolve().parent.parent / "data"


def run(ad, cfg, outdir, sampler, quick=False, repeats=None):
    files = ad.inputs()
    reps = 1 if quick else (repeats or cfg.get("repeats", 3))
    clips = [(f, *ad.load_clip(f)) for f in files]
    for f, w, sr in clips:
        ad.process(w, sr)
    passes = []
    t0 = time.monotonic()
    for r in range(reps):
        a = time.monotonic()
        for f, w, sr in clips:
            out = ad.process(w, sr)
            if r == 0:
                sf.write(outdir / "outputs" / (Path(f).stem + "_voice.wav"), np.asarray(out, dtype=np.float32).reshape(-1), sr)
        wall = time.monotonic() - a
        audio = sum(w.shape[-1] / sr for _, w, sr in clips)
        passes.append({"pass": r, "wall_s": wall, "audio_s": audio, "rtfx": audio / wall})
    t1 = time.monotonic()
    peak = sampler.peak_mib(t0, t1)
    v = [p["rtfx"] for p in passes]
    return {
        "workload_id": cfg["workload_id"], "passes": passes, "clips": [Path(f).name for f, _, _ in clips],
        "speed": {"value": round(float(np.median(v)), 1), "unit": "RTFx",
                  "label": "Input audio seconds per wall second, offline mode, one file at a time", "higher_is_better": True},
        "vram_peak_mib": peak, "vram_peak_gib": round(peak / 1024, 3) if peak else None,
        "vram_peak_basis": "device memory.used peak (nvidia-smi 100 ms sampling) during the timed passes, whole GPU",
    }