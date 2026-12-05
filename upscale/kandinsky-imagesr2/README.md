# Kandinsky ImageSR 2.0 upscaling: official BF16 eager vs stella-imagesr2

Times three engines on the four gomodel.ai upscaling workloads, one engine and one workload per process.

| Workload id | Input | Scale | Output |
|---|---|---:|---|
| `sr2-rgb-2k-square-c0` | 1024×1024 | ×2 | 2048×2048 |
| `sr2-rgb-2k-portrait-c0` | 832×1216 | ×2 | 1664×2432 |
| `sr2-rgb-4k-square-c0` | 1024×1024 | ×4 | 4096×4096 |
| `sr2-rgb-4k-portrait-c0` | 832×1216 | ×4 | 3328×4864 |

Creativity 0, batch 1. A timed run is wall time from an RGB `uint8` array in host memory to the upscaled RGB `uint8` array in host memory. Two warm-up runs, then five timed runs; the reported speed is the median of the five. Peak memory is NVML device `used` (GiB = 2^30 bytes), sampled every 5 ms over the warm-up and timed runs.

Inputs are scikit-image's bundled public-domain photographs resized with Lanczos (`inputs.py`): `astronaut` to 1024×1024 and `coffee`, rotated to portrait, to 832×1216.

## Engines and pinned revisions

| Engine | Code | Weights |
|---|---|---|
| Official BF16 eager | `kandinsky-image-sr` 1.1.1 wheel from `kandinskylab/Kandinsky-ImageSR-2.0-GGUF@a7404c7`, PyTorch 2.14.1+cu130, `KandinskyImageSRPipeline(dtype=bfloat16)`, no compile | `kandinskylab/Kandinsky-ImageSR-2.0@124c46d` |
| stella-imagesr2 `original` | `github.com/stella-sh/stella-imagesr2@a2f26c9`, Python ctypes API, exact plan pins `plans_sm120_lossless.txt` on RTX 5090 only (the pins are sm_120 choices; other GPUs use the engine's heuristics) | `stella-sh/stella-imagesr2@a0b6b40` |
| stella-imagesr2 `fast` | same build, `plans_sm120_fast.txt` on RTX 5090 only. The preset picks its kernels per GPU: NVFP4 on 5090, FP8 on 4090, INT8 W8A8 on 3090 | same |

## Run it

On a Linux box with one NVIDIA GPU (driver ≥ 580; tested in `nvidia/cuda:12.9.1-cudnn-devel-ubuntu24.04`):

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench/upscale/kandinsky-imagesr2
./setup.sh      # apt packages, venv, PyTorch, official wheel, builds stella-imagesr2, downloads ~18 GB of weights
./run_all.sh    # 12 processes (3 engines × 4 workloads) → results/*.json, results/summary.{txt,json}
```

One cell: `python bench_sr2.py --engine stella-fast --workload 4k-square --out results/stella-fast_4k-square.json`.

`results/host/` records `nvidia-smi -q`, the power limit, driver, CPU, PCIe link, `pip freeze` and the engine commit. `summarize.py` also prints PSNR of each stella-imagesr2 output against the official BF16 output on the same input; that is a check on these two inputs only, not the publisher's five-case quality figure (its test images are not in the stella-imagesr2 repository).

The stella-imagesr2 README's own `upscale_sm120_cli --mode bench` needs `./bench_imgs` and `./golden`, which the repository does not ship, so this runner drives the engine through its Python API instead.