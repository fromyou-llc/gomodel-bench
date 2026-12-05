"""Full-duplex speech-to-speech workload (Haru).

duplex-s2s-133ms-frames: user audio = LibriSpeech test-clean utterances 1..N concatenated, resampled to 24 kHz,
fed 3200 samples (133.3 ms) per step. One session: start() then `frames` step() calls (default 450 = 60 s).
Warm-up: one untimed 60-frame session. Timed: `repeats` sessions (default 3).
Speed = median wall ms per step() over all timed steps / 133.33 ms  (RTF; below 1 keeps up with live audio).
"""
import time
import numpy as np, soundfile as sf
from workloads.stt import load_set


def user_audio(seconds):
    items, _ = load_set(60, 0)
    a = np.concatenate([it["audio"] for it in items])
    import torch, torchaudio
    a = torchaudio.functional.resample(torch.from_numpy(a), 16000, 24000).numpy().astype(np.float32)
    return a[: int(seconds * 24000)]


def run(ad, cfg, outdir, sampler, quick=False, repeats=None):
    frames = 30 if quick else cfg.get("frames", 450)
    reps = 1 if quick else (repeats or cfg.get("repeats", 3))
    ua = user_audio(frames * 3200 / 24000 + 1)
    def session(n, keep=False):
        s = ad.session(); steps = []; out = []
        f = s.start()
        for k in range(n):
            chunk = ua[k * 3200:(k + 1) * 3200]
            a = time.monotonic()
            f = s.step(chunk)
            from adapters.base import sync; sync()
            steps.append((time.monotonic() - a) * 1000)
            if keep:
                out.append(np.asarray(f.audio.detach().float().cpu() if hasattr(f.audio, "detach") else f.audio, dtype=np.float32).reshape(-1))
        return steps, out
    if not quick:
        session(60)
    allsteps = []; t0 = time.monotonic()
    for r in range(reps):
        st, out = session(frames, keep=(r == 0))
        allsteps.append(st)
        if out:
            sf.write(outdir / "outputs" / "model_audio_session0.wav", np.concatenate(out), 24000)
    t1 = time.monotonic()
    flat = [x for s in allsteps for x in s]
    peak = sampler.peak_mib(t0, t1)
    med = float(np.median(flat))
    return {"workload_id": cfg["workload_id"], "step_ms": allsteps,
            "step_ms_median": med, "step_ms_p95": float(np.percentile(flat, 95)), "step_ms_max": float(max(flat)),
            "speed": {"value": round(med / (3200 / 24000 * 1000), 4), "unit": "RTF",
                      "label": "Median wall ms per 133 ms duplex frame / 133 ms", "higher_is_better": False},
            "vram_peak_mib": peak, "vram_peak_gib": round(peak / 1024, 3) if peak else None,
            "vram_peak_basis": "device memory.used peak (nvidia-smi 100 ms sampling) during the timed sessions, whole GPU"}