#!/usr/bin/env bash
# run one case on this pod: runcase.sh <case> ; results to /opt/gmb/results/<case>.json
set -uo pipefail
export PATH=/root/.local/bin:$PATH HF_HUB_OFFLINE=1
export GMB_DIFFUSERS_COMMIT=f982295e2833b737f19b48de06cf1311aafb7462 GMB_LTX_COMMIT=c3a7efb18256cba2d76cc32f5b47811d7c9ad642
[ -f /opt/gmb/machine.env ] && source /opt/gmb/machine.env   # optional: GMB_MACHINE_ID / GMB_HOST_COUNTRY for the result JSON
cd /opt/gmb/bench/video
mkdir -p /opt/gmb/results
C=$1; shift
PY=/opt/gmb/venv-diffusers/bin/python
M=/opt/gmb/models
case "$C" in
  minimax-h3-int8|minimax-h3-bf16-offload|pika-h3-flex)
    $PY run_diffusers.py --case $C --warmup 1 --runs 3 --out /opt/gmb/results/$C.json "$@" ;;
  kandinsky-vsr2-x2)
    [ -f inputs/vsr_640x352_121f.npy ] || HF_HUB_OFFLINE=0 $PY make_vsr_input.py inputs/vsr_640x352_121f.npy
    $PY run_diffusers.py --case $C --warmup 1 --runs 3 --out /opt/gmb/results/$C.json "$@" ;;
  wan22-ti2v-5b|wan22-ti2v-5b-offload|wan22-ti2v-5b-offload-vaetiling)
    $PY run_diffusers.py --case $C --width 1280 --height 704 --num-frames 121 --warmup 1 --runs 3 --out /opt/gmb/results/$C.json "$@" ;;
  ltx25-nvfp4|ltx25-fp8cast|ltx25-fp8cast-offload)
    Q=nvfp4-prequant; T=$M/ltx-2.5/diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors; OFF=""
    if [ $C != ltx25-nvfp4 ]; then Q=fp8-cast; T=$M/ltx-2.5/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors; fi
    # LTX-2 README for GPU memory limits: --quantization fp8-cast --offload cpu (weights pinned in RAM, streamed per layer)
    if [ $C = ltx25-fp8cast-offload ]; then OFF="--offload cpu"; fi
    /opt/gmb/LTX-2/.venv/bin/python run_ltx.py --case $C --warmup 1 --runs 3 --out /opt/gmb/results/$C.json -- \
      --transformer-path $T --quantization $Q $OFF \
      --text-encoder-path $M/ltx-2.5/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors \
      --video-vae-path $M/ltx-2.5/vae/ltx-2.5-video-vae-bf16.safetensors \
      --audio-vae-path $M/ltx-2.5/vae/ltx-2.5-audio-vae-bf16.safetensors \
      --spatial-upsampler-path $M/ltx-2.5/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors \
      --width 1280 --height 704 --num-frames 121 --frame-rate 24 --seed 42 --output-path /opt/gmb/results/$C.mp4 \
      --prompt "$(cat prompts/t2va.txt)" "$@" ;;
  sdcpp-h3-q4km)
    $PY run_sdcpp.py --case $C --warmup 1 --runs 3 --out /opt/gmb/results/$C.json --width 1344 --height 768 --frames 124 --steps 50 -- \
      --diffusion-model $M/h3-gguf/minimax_h3_fl2va-Q4_K_M.gguf --llm $M/h3-gguf/qwen3vl_32b_minimax_h3-Q4_K_M.gguf \
      --vae $M/h3-gguf/vae/minimax_h3_video_vae_fp16.safetensors --audio-vae $M/h3-gguf/vae/minimax_h3_audio_vae_fp32.safetensors \
      --cfg-scale 1.0 --offload-to-cpu "$@" ;;
  sdcpp-wan22-ti2v-5b-q8|sdcpp-wan22-ti2v-5b-q8-vaetiling)
    X=""; [ $C = sdcpp-wan22-ti2v-5b-q8-vaetiling ] && X="--vae-tiling"   # sd.cpp spatial VAE tiling for 24 GB cards
    $PY run_sdcpp.py --case $C --warmup 1 --runs 3 --out /opt/gmb/results/$C.json --width 1280 --height 704 --frames 121 --steps 50 \
      --cfg 5.0 --negative-file wan-negative.txt -- \
      --diffusion-model $M/wan-gguf/Wan2.2-TI2V-5B-Q8_0.gguf --t5xxl $M/wan-gguf/umt5-xxl-encoder-Q8_0.gguf \
      --vae $M/wan-gguf/split_files/vae/wan2.2_vae.safetensors --cfg-scale 5.0 --flow-shift 5.0 --sampling-method euler $X "$@" ;;
  *) echo "unknown case $C"; exit 2;;
esac