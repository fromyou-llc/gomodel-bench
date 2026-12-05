#!/usr/bin/env bash
# gomodel-bench/image/fetch.sh <model-key> [hf_home=/workspace/hf]
# Downloads exactly the files each runner loads, at pinned revisions. Gated repos need `hf auth login`
# (accept the licence on the model page first).
set -euo pipefail
KEY=${1:?model key}
export HF_HOME=${2:-${HF_HOME:-/workspace/hf}}
HF=${HF:-hf}
# Runners load with HF_HUB_OFFLINE=1; refs/main is pointed at the pinned revision so every loader
# (including modular pipelines that name the repo without a revision) reads exactly that snapshot.
dl() {
  local repo=$1; shift; local rev=$2
  "$HF" download "$repo" "$@" >/dev/null
  local d="$HF_HOME/hub/models--${repo//\//--}"
  mkdir -p "$d/refs" && printf %s "$rev" > "$d/refs/main"
}
case "$KEY" in
qwen-image-2.1-turbo) dl Qwen/Qwen-Image-2.1-Turbo --revision fc13ba1986fcb905854dc8de2f52eee395f49b5b ;;
qwen-image-2.1)       dl Qwen/Qwen-Image-2.1 --revision d26bb61231c349cf6b7896fa83353113880e1ba3 ;;
krea-2-turbo)         dl krea/Krea-2-Turbo --revision 98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7 --exclude "turbo.safetensors" ;;
moss-image-sft)       dl OpenMOSS-Team/MOSS-Image-SFT --revision f972bd4b4b9e3852133cc5da954d87bc32cd8fb9 ;;
flux-3-image-klein)   dl black-forest-labs/flux-3-image-klein --revision 3b767ff9b5261d71645e2ec49d87d298d955238d \
                        --include "*.json" --include "transformer/*" --include "text_encoder/*" --include "vae/*" ;;
p-image-oss)          dl PrunaAI/P-Image-OSS --revision e6030847022639fea1ca0a52cf7f945ba5ae8d07 \
                        --exclude "prompt_upsampler/*" ;;
minimax-h3-image)     dl MiniMaxAI/MiniMax-H3-Image --revision 8ced60068623def5b74b4d10558117cb61d6482d \
                        --exclude "transformer/*" --exclude "vae/*" --exclude "examples/*" --exclude "assets/*" ;;
ming-image-0.2-design) dl inclusionAI/Ming-Image-0.2-Design --revision 0d203f806e99f4979d26ea3d19f60a7bd4f2292b ;;
# ComfyUI packs (files as the Comfy templates load them; the runner links them into ComfyUI/models)
comfy-qwen-image-2.1-turbo) dl Comfy-Org/Qwen-Image-2.1 --revision aacf31a6d48e707f352ecba714cee0680da3479b \
                        --include diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors --include text_encoders/qwen3vl_8b_int8_convrot.safetensors --include vae/qwen_image_2.1_vae_bf16.safetensors ;;
comfy-qwen-image-2.1) dl Comfy-Org/Qwen-Image-2.1 --revision aacf31a6d48e707f352ecba714cee0680da3479b \
                        --include diffusion_models/qwen_image_2.1_int8_convrot.safetensors --include text_encoders/qwen3vl_8b_int8_convrot.safetensors --include vae/qwen_image_2.1_vae_bf16.safetensors ;;
comfy-krea-2-turbo)   dl Comfy-Org/Krea-2 --revision 588feaf955b08b9ac4723eeb751752ab045dba71 \
                        --include diffusion_models/krea2_turbo_fp8_scaled.safetensors --include text_encoders/qwen3vl_4b_fp8_scaled.safetensors --include vae/qwen_image_vae.safetensors ;;
comfy-flux-3-image-klein) dl black-forest-labs/flux-3-image-klein-comfy --revision 09192d1abae1e57e1a2fcbc5b701cd1d9e2abd51 \
                        --include diffusion_models/flux3-image-klein-int8-convrot.safetensors --include text_encoders/qwen3vl_4b_int8_convrot.safetensors --include vae/flux2-vae.safetensors ;;
comfy-moss-image-sft) dl Comfy-Org/MOSS-Image --revision 2929efe3cdd506c0a430bcfca70a9a8d805cc095 \
                        --include diffusion_models/moss_image_sft_int8_convrot.safetensors --include text_encoders/qwen3.5_9b_w4a8_gptq.safetensors --include vae/flux2-vae_small.safetensors ;;
comfy-fibo-2.0-edit-turbo) dl Comfy-Org/Fibo-2.0 --revision 4742d4bec410034142c8e65559e5f00c6f29eccb \
                        --include diffusion_models/fibo2_edit_turbo_int8_convrot.safetensors --include text_encoders/qwen3vl_4b_bf16.safetensors --include vae/flux2-vae.safetensors ;;
comfy-p-image-oss)    dl PrunaAI/P-Image-OSS-Comfy --revision 177745a635feb2f0adf3db3693297cb63fea3dda \
                        --include diffusion_models/p-image-oss_w4a8.safetensors --include text_encoders/p-image-oss_text_encoder_w4a8.safetensors --include vae/p-image-oss_vae_bf16.safetensors ;;
comfy-minimax-h3-image) dl Comfy-Org/MiniMax-H3-Image --revision a70325ac34ca5c0c83df578bb5e02237460c1d8d \
                        --include diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors --include text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors --include vae/minimax_h3_image_vae_fp16.safetensors ;;
comfy-ming-image-0.2-design) dl Comfy-Org/Ming-Image --revision 6d403d8d73dcad7de33d60c856ceeb1e6a90e591 \
                        --include diffusion_models/ming_image_0.2_design_int8_convrot.safetensors --include text_encoders/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors --include vae/ming_image_vae_bf16.safetensors ;;
*) echo "unknown model $KEY"; exit 2;;
esac
echo "fetched $KEY into $HF_HOME"