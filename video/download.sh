#!/usr/bin/env bash
# gomodel-bench/video/download.sh <minimax|pika|ltx|kvsr|wan|gguf|wan-gguf> — fetch pinned weights into the HF cache
# (or --local-dir for the split-file packs). LTX-2.5 is gated: accept its terms and export HF_TOKEN first.
set -euo pipefail
WHAT=${1:?minimax|pika|ltx|kvsr|gguf}
MODELS=${MODELS:-/opt/gmb/models}
HF=${HF:-hf}
case "$WHAT" in
minimax)  # t2va workflow: transformer/ + shared components (Diffusers layout)
  $HF download MiniMaxAI/MiniMax-H3 --revision 12253298adb81e36757eabebb81d2ba1c0cc70cc \
    "model_index.json" "modular_model_index.json" "transformer/*" "text_encoder/*" "vae/*" \
              "audio_vae/*" "tokenizer/*" "processor/*" "scheduler/*" "audio_scheduler/*" >/dev/null ;;
pika)     # adapter + schedulers; base components come from MiniMaxAI/MiniMax-H3 (above)
  $HF download Pika-Labs/Pika-H3-Flex --revision ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56 \
    "modular_model_index.json" "fl2va/*" "scheduler/*" "audio_scheduler/*" >/dev/null ;;
ltx)
  $HF download Lightricks/LTX-2.5 --revision 69ecadd4932572caf956135d41cbcdbd697aa442 \
    diffusion_models/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors \
    diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors \
    text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors \
    vae/ltx-2.5-video-vae-bf16.safetensors vae/ltx-2.5-audio-vae-bf16.safetensors \
    latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors \
    --local-dir "$MODELS/ltx-2.5" >/dev/null ;;
kvsr)
  $HF download kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers \
    --revision 8e0e442f31ddb946d5249da15f4d4ab1eff3bbb4 >/dev/null ;;
wan)
  $HF download Wan-AI/Wan2.2-TI2V-5B-Diffusers --revision b8fff7315c768468a5333511427288870b2e9635 >/dev/null ;;
gguf)
  $HF download leejet/MiniMax-H3-GGUF --revision eee1dd2f05b755b28bd1b785925cbfeebfcba9d9 \
    minimax_h3_fl2va-Q4_K_M.gguf qwen3vl_32b_minimax_h3-Q4_K_M.gguf --local-dir "$MODELS/h3-gguf" >/dev/null
  $HF download Comfy-Org/MiniMax-H3 --revision 4b53a35191437de05370da548e59aeabe2a5a09a \
    vae/minimax_h3_video_vae_fp16.safetensors vae/minimax_h3_audio_vae_fp32.safetensors \
    --local-dir "$MODELS/h3-gguf" >/dev/null ;;
wan-gguf)  # community GGUF pack for stable-diffusion.cpp (files named in sd.cpp docs/models/wan.md)
  $HF download QuantStack/Wan2.2-TI2V-5B-GGUF --revision 57437632ddd08bdcbd1508c866aa22e126ed51d2 \
    Wan2.2-TI2V-5B-Q8_0.gguf --local-dir "$MODELS/wan-gguf" >/dev/null
  $HF download city96/umt5-xxl-encoder-gguf --revision b535255bee98c2b0a59ea7c0ae2dcd0c6657b3b7 \
    umt5-xxl-encoder-Q8_0.gguf --local-dir "$MODELS/wan-gguf" >/dev/null
  $HF download Comfy-Org/Wan_2.2_ComfyUI_Repackaged --revision 5df3a4a3ed0628002308022198249dbbbd045d09 \
    split_files/vae/wan2.2_vae.safetensors --local-dir "$MODELS/wan-gguf" >/dev/null ;;
*) echo "unknown $WHAT"; exit 2;;
esac
echo "downloaded $WHAT"