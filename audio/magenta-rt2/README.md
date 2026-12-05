# Magenta RealTime 2 Base: official Python vs audio.cpp (F16, Q8_0)

Workload `magenta-rt2-offline-base`: one persistent session per engine on one GPU, 8 host threads, a 2 s warm-up request, then four 30 s requests (three styles, then the first style again; `cases.json`). Temperature 1.3, top-k 40, style guidance 3, note/drum guidance 1, text mapper on, seed 0 (every engine's default). Speed is RTF: wall seconds per second of audio, averaged over the four measured requests, including style conditioning and full waveform generation. Peak memory is NVML device `used`, sampled every 10 ms over the whole process (model preparation and generation).

This follows the method on the `audio-cpp/Magenta-RealTime-2-GGUF` model card; the card does not name its three styles, so the ones here are the three prompts from audio.cpp's own `tests/magenta_realtime_2/cases.json`.

## Engines and pinned revisions

| Engine | Code | Weights |
|---|---|---|
| Official Python (JAX) | `github.com/magenta/magenta-realtime@694a545`, `jax[cuda13]==0.12.1`, `flax==0.12.12`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, driven by audio.cpp's `tests/magenta_realtime_2/benchmark.py` (official `embed_style` + `generate`) | `google/magenta-realtime-2@010aa0d` (`checkpoints/mrt2_base.safetensors`, `resources/`) |
| audio.cpp F16 | `github.com/0xShug0/audio.cpp@6f2aa49`, CUDA built for the local GPU (`native`), `magenta_validation … cuda offline` | `audio-cpp/Magenta-RealTime-2-GGUF@16ebc99` `magenta-rt2-base-f16.gguf` |
| audio.cpp Q8_0 | same | `magenta-rt2-base-q8_0.gguf` |

## Run it

On a Linux box with one NVIDIA GPU (driver ≥ 580; tested in `nvidia/cuda:12.9.1-cudnn-devel-ubuntu24.04`):

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench/audio/magenta-rt2
./setup.sh      # builds audio.cpp with CUDA, installs the official package, downloads ~19 GB of weights
./run_all.sh    # audio.cpp F16, Q8_0, then official → results/<engine>/metrics.csv, results/summary.{txt,json}
```

`results/<engine>/metrics.csv` has every request's wall time and audio length; `results/<engine>_vram.json` the NVML peak; `results/host/` the GPU, power limit, driver, CPU and package versions.
## Notes

- The official system's speed depends heavily on the JAX version, which the model card does not state. On the same RTX 5090 an 8 s request ran at RTF 1.02 with JAX 0.10.1 (the version in magenta-realtime's `uv.lock`, CUDA 12 or 13 alike) and 0.63 with JAX 0.12.1, the newest release and what `pip install magenta-rt "jax[cuda13]"` from the official install guide resolves to today. This runner pins 0.12.1.
- With JAX's default preallocation the process holds 75% of the card regardless of the model; this runner turns preallocation off so the NVML peak reflects the model (about 17 GB, in line with the card's 16,946 MiB).
