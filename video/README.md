# Video runners

Timed runs behind the gomodel.ai `/video` board. One clip per run, one process, models loaded once; **warm-up runs are never timed**, the reported speed is the **median of the timed runs (s/clip)**.

What every result JSON (`/opt/gmb/results/<case>.json`) records:
- every run: wall seconds, device memory peak, host RAM peak, board power peak, frame count;
- `vram_used_peak_mib`: NVML device memory *used* (whole GPU) sampled every 50 ms during the run, not an allocator figure;
- `host_rss_peak_mib`: resident set size of the benchmark process tree (pinned host buffers included) sampled every 50 ms; this is the host RAM a CPU-offload recipe holds;
- `env`: `nvidia-smi` power limit / enforced limit / driver / PCIe link, CPU, host RAM, torch + CUDA, `pip freeze`, `nvidia-smi -q`, and a hash of every harness file.

Timing scope per runner:
- `run_diffusers.py`: pipeline call → decoded frames (and the audio waveform) on the host. MP4 encode is excluded.
- `run_ltx.py`: `DistilledPipeline.stream_chunks()` → every chunk denoised and decoded (video + audio). MP4 encode is excluded. The pipeline is built exactly as `python -m ltx_pipelines.distilled` builds it; everything after `--` is parsed by that module's own argument parser.
- `run_sdcpp.py`: starts `sd-server` once with the given model flags, then per run `POST /sdcpp/v1/vid_gen` → job `completed` (includes the server's own output encoding).

## Reproduce (one rented RTX 5090, Ubuntu 24.04, `nvidia/cuda:13.2.1-devel-ubuntu24.04`)

```bash
git clone https://github.com/fromyou-llc/gomodel-bench /opt/gmb/bench && cd /opt/gmb/bench && git checkout <commit>
cd video
./setup.sh diffusers        # torch 2.13.0+cu132, diffusers @ f982295e, transformers 5.15.0, peft 0.20.0, accelerate 1.14.0
./setup.sh ltx              # Lightricks/LTX-2 v1.6.3 (c3a7efb), uv sync --extra natten --group kernels (nvfp4 for sm_120)
./setup.sh sdcpp            # leejet/stable-diffusion.cpp @ 2759cb05, CUDA build for sm_120
hf auth login               # LTX-2.5 is gated: accept its terms on Hugging Face first
./download.sh minimax; ./download.sh pika; ./download.sh ltx; ./download.sh kvsr; ./download.sh wan; ./download.sh gguf; ./download.sh wan-gguf
echo 'export GMB_MACHINE_ID=<your host id> GMB_HOST_COUNTRY=<cc>' > /opt/gmb/machine.env
./runcase.sh <case>         # writes /opt/gmb/results/<case>.json (+ .mp4 of the last timed clip)
```

`runcase.sh` holds the exact command for every case:

| case | model / weights (pinned) | engine and recipe | workload |
| --- | --- | --- | --- |
| `minimax-h3-int8` | MiniMaxAI/MiniMax-H3 @ 12253298 | Diffusers: the documented 24–32 GB recipe, torchao int8 weight-only transformer + text encoder, transformer blocks streamed from CPU, text encoder leaf-level group offload, VAEs on GPU | t2va 1344×768, 124 frames, 24 fps, 50 steps (49 evaluations), seed 42 |
| `minimax-h3-bf16-offload` | same | Diffusers, BF16, same streaming without quantization | same |
| `pika-h3-flex` | Pika-Labs/Pika-H3-Flex @ ca45d99 (FL2VA adapter + schedulers) on MiniMax-H3 @ 12253298 base | Diffusers: Pika's example recipe (transformer blocks streamed, text encoder Accelerate `cpu_offload`, VAEs fp32), base loaded through the "Reusing a loaded MiniMax-H3" recipe | t2va 1344×768, 124 frames, 24 fps, 6 steps, seed 42 |
| `ltx25-nvfp4` | Lightricks/LTX-2.5 @ 69ecadd, distilled NVFP4 transformer | ltx-pipelines `distilled`, `--quantization nvfp4-prequant` | t2av 1280×704, 121 frames, 24 fps, two-stage distilled (8 + 3 steps), seed 42 |
| `ltx25-fp8cast` | same, distilled BF16 transformer | ltx-pipelines `distilled`, `--quantization fp8-cast` | same |
| `ltx25-fp8cast-offload` | same | ltx-pipelines `distilled`, `--quantization fp8-cast --offload cpu` (LTX-2 README's setting for limited GPU memory) | same |
| `sdcpp-h3-q4km` | leejet/MiniMax-H3-GGUF @ eee1dd2 (Q4_K_M DiT + Q4_K_M Qwen3-VL-32B), Comfy-Org/MiniMax-H3 @ 4b53a35 VAEs | stable-diffusion.cpp sd-server, `--offload-to-cpu`, cfg 1 | t2va 1344×768, 124 frames, 24 fps, 50 steps, seed 42 |
| `wan22-ti2v-5b` | Wan-AI/Wan2.2-TI2V-5B-Diffusers @ b8fff73 | Diffusers model-card example (VAE fp32, pipeline on GPU) | t2v 1280×704, 121 frames, 24 fps, 50 steps, guidance 5.0 |
| `wan22-ti2v-5b-offload` | same | Diffusers model-card example plus `enable_model_cpu_offload()` (the on-GPU version runs out of memory on 32 GB at this size) | same |
| `wan22-ti2v-5b-offload-vaetiling` | same | as `wan22-ti2v-5b-offload` plus `pipe.vae.enable_tiling()` (for 24 GB cards) | same |
| `sdcpp-wan22-ti2v-5b-q8` | QuantStack/Wan2.2-TI2V-5B-GGUF @ 5743763 (Q8_0), city96/umt5-xxl-encoder-gguf @ b535255 (Q8_0), Comfy-Org/Wan_2.2_ComfyUI_Repackaged @ 5df3a4a (VAE) | stable-diffusion.cpp sd-server, all weights on GPU, euler, flow shift 5.0, cfg 5, model card's negative prompt (`prompts/wan-negative.txt`) | same |
| `sdcpp-wan22-ti2v-5b-q8-vaetiling` | same | as `sdcpp-wan22-ti2v-5b-q8` plus `--vae-tiling` (for 24 GB cards) | same |
| `kandinsky-vsr2-x2` | kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers @ 8e0e442 | Diffusers model-card recipe (model CPU offload, flex attention, compiled repeated blocks, 2 steps) | ×2 video super-resolution, 640×352 → 1280×704, 121 frames (input: `make_vsr_input.py`) |

The text prompt for every generation case is `prompts/t2va.txt`.