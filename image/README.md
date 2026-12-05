# Image runners

Text-to-image and edit timings for open image models on a single rented GPU, with public engines at pinned revisions.
Every row on gomodel.ai's image board that shows a reproduce command came from these scripts.

## What is measured

- **Workloads** (the id names the settings; rows compare only inside one id):
  - `img-t2i-1024-b1-s<steps>-<cfg>-gmb8v1`: text-to-image, 1024x1024 output, batch 1, the publisher's recommended
    steps and guidance, the 8 prompts in [`prompts.json`](prompts.json) used as written (no prompt expansion/upsampler).
  - `...-canvas4mp-...`: MiniMax-H3-Image and P-Image-OSS generate any request below 4 MP on a 2048x2048 canvas and
    resize it to the requested 1024x1024 (their pipelines' default); the id says so.
  - `img-edit-1024-b1-s4-nocfg-gmb8v1`: instruction edit of one fixed 1024x1024 photo
    ([`input/make_edit_source.py`](input/make_edit_source.py), sha256-checked) with the 8 edit instructions in `prompts.json`.
- **Speed**: 2 untimed warm-up images, then one timed image per prompt (8). A sample is wall time from the pipeline
  call (Diffusers) or `POST /prompt` (ComfyUI) to the decoded image in host memory: text encoding, denoising and VAE
  decode included; PNG encoding excluded. The row value is the median of the 8 samples (s/img).
- **Memory**: NVML device memory `used` on GPU 0 (all processes, binary GiB), peak of 10 ms samples across the timed
  images. Host RAM: peak RSS of the process tree (50 ms samples); reported for rows that stream weights from host memory.
- **Placement** (`--offload`): `none` = every component resident on the GPU; `te-group` = the text encoder is streamed
  leaf by leaf from pinned host memory (Diffusers group offloading on a CUDA stream), everything else resident;
  `group-block` = the transformer is streamed block by block as well (models larger than the card).
  ComfyUI runs with its default flags and its own memory management.

## Run

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench/image
./setup.sh diffusers            # /opt/gmb/venv-diffusers  (torch 2.13.0+cu132, diffusers f982295e)
./setup.sh comfy                # /opt/gmb/ComfyUI v0.47.0 + /opt/gmb/venv-comfy
hf auth login                   # only for gated repos (accept the licence on the model page first)
export HF_HOME=/workspace/hf
./fetch.sh qwen-image-2.1-turbo # pinned snapshot; see fetch.sh for every key
/opt/gmb/venv-diffusers/bin/python run_diffusers.py --model qwen-image-2.1-turbo --offload te-group --out results/qwen-image-2.1-turbo.json
./fetch.sh comfy-krea-2-turbo
/opt/gmb/venv-comfy/bin/python run_comfy.py --model comfy-krea-2-turbo --out results/comfy-krea-2-turbo.json
```

The result JSON keeps every raw sample, the GPU (name, driver, enforced power limit, PCIe link), CPU, host RAM,
engine and weight revisions and this repository's commit. `capture_host.sh <dir>` saves `nvidia-smi -q`, `lscpu` and
`pip freeze` beside it.

## Checks before timing

- `vet_gpu.py`: 20 s of a 4608x3840x20480 BF16 GEMM with NVML clock/power sampling. A healthy RTX 5090 at its
  575-600 W limit sustains about 225-232 TFLOPS at about 2.7 GHz; hosts well below that (we saw 150-182 TFLOPS at
  1.8-2.2 GHz on power-capped machines) are not used. The enforced power limit must be within 5% of the row's.
- `validate_comfy.py`: checks every ComfyUI graph in `run_comfy.py` against the installed ComfyUI's `/object_info`
  (node names, required inputs, model file lists) on the CPU, before any GPU time is spent.

## Commands per row

See [`ROWS.md`](ROWS.md) for the exact command behind each published row.