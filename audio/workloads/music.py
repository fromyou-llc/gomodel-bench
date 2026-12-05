"""Music workload: one fixed song prompt (data/music_prompt.json), publisher default settings.

music-song-60s-default: style text + two-section lyrics, target length 60 s where the engine takes a length,
otherwise the engine's own length for these lyrics (recorded). Warm-up: 1 untimed generation.
Timed: `repeats` generations (default 3, seeds 0,1,2). Each: call -> whole waveform in host memory.
Speed = wall seconds per minute of audio returned (wall_s / audio_s * 60), median of the timed generations.
"""
import json, time
from pathlib import Path
import numpy as np, soundfile as sf

DATA = Path(__file__).resolve().parent.parent / "data"


def run(ad, cfg, outdir, sampler, quick=False, repeats=None):
    p = json.loads((DATA / "music_prompt.json").read_text())
    reps = 1 if quick else (repeats or cfg.get("repeats", 3))
    if not quick:
        ad.generate(p, seed=1234)
    gens = []
    t0 = time.monotonic()
    for seed in range(reps):
        a = time.monotonic()
        audio, sr = ad.generate(p, seed=seed)
        wall = time.monotonic() - a
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim == 2 and audio.shape[0] <= 2:
            audio = audio.T
        dur = audio.shape[0] / sr
        sf.write(outdir / "outputs" / f"seed{seed}.flac", audio, sr)
        gens.append({"seed": seed, "wall_s": wall, "audio_s": dur, "s_per_min": wall / dur * 60, "sr": sr,
                     "channels": 1 if audio.ndim == 1 else audio.shape[1]})
    t1 = time.monotonic()
    peak = sampler.peak_mib(t0, t1)
    v = [g["s_per_min"] for g in gens]
    return {
        "workload_id": cfg["workload_id"], "generations": gens, "prompt": p,
        "speed": {"value": round(float(np.median(v)), 2), "unit": "s/min audio",
                  "label": "Warm wall seconds per minute of audio, publisher default settings", "higher_is_better": False},
        "vram_peak_mib": peak, "vram_peak_gib": round(peak / 1024, 3) if peak else None,
        "vram_peak_basis": "device memory.used peak (nvidia-smi 100 ms sampling) during the timed generations, whole GPU",
    }