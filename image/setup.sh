#!/usr/bin/env bash
# gomodel-bench/image/setup.sh <diffusers|comfy|ming> [prefix=/opt/gmb]
# Builds one pinned environment on an Ubuntu 24.04 host with an NVIDIA driver
# (tested image: nvidia/cuda:13.2.1-devel-ubuntu24.04, RTX 5090). Every engine is pinned below.
set -euo pipefail
WHAT=${1:?diffusers|comfy|ming}
PREFIX=${2:-/opt/gmb}
HERE=$(cd "$(dirname "$0")" && pwd)

DIFFUSERS_COMMIT=f982295e2833b737f19b48de06cf1311aafb7462   # huggingface/diffusers main, 2026-12-04
COMFY_TAG=v0.47.0                                            # Comfy-Org/ComfyUI release, 2026-12-02
MING_COMMIT=${MING_COMMIT:-}                                 # inclusionAI/Ming-Image (set by fetch log)
TORCH_INDEX=https://download.pytorch.org/whl/cu132
TORCH_VER=2.13.0

mkdir -p "$PREFIX"
if ! command -v uv >/dev/null; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi
export PATH="$HOME/.local/bin:$PATH"
if ! command -v git >/dev/null || ! command -v cmake >/dev/null || [ ! -f /usr/include/python3.12/Python.h ]; then
  # python3.12-dev: Triton (used by some pipelines' kernels) compiles a small C helper against Python.h
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git build-essential cmake curl jq libgl1 libglib2.0-0 python3.12-dev >/dev/null
fi

# GeForce GPUs do not support CUDA forward compatibility: if the image's compat libcuda shadows the host driver
# (error 803, "unsupported display driver / cuda driver combination"), drop it from the loader path.
if ls /etc/ld.so.conf.d/ 2>/dev/null | xargs -r -I{} grep -l "compat" /etc/ld.so.conf.d/{} >/dev/null 2>&1; then
  for f in $(grep -l "cuda-[0-9.]*/compat" /etc/ld.so.conf.d/* 2>/dev/null); do sed -i "/compat/d" "$f"; done
  ldconfig
fi

COMMON="nvidia-ml-py psutil pillow numpy huggingface-hub[hf_xet] safetensors"
case "$WHAT" in
diffusers)
  uv venv -q -p 3.12 "$PREFIX/venv-diffusers"
  VIRTUAL_ENV="$PREFIX/venv-diffusers" uv pip install -q torch==$TORCH_VER torchvision --index-url "$TORCH_INDEX"
  VIRTUAL_ENV="$PREFIX/venv-diffusers" uv pip install -q \
    "diffusers @ git+https://github.com/huggingface/diffusers@${DIFFUSERS_COMMIT}" \
    transformers==5.17.0 accelerate==1.14.0 sentencepiece protobuf $COMMON
  echo "diffusers env: $PREFIX/venv-diffusers"
  ;;
comfy)
  [ -d "$PREFIX/ComfyUI" ] || git clone -q https://github.com/Comfy-Org/ComfyUI.git "$PREFIX/ComfyUI"
  git -C "$PREFIX/ComfyUI" checkout -q "$COMFY_TAG"
  uv venv -q -p 3.12 "$PREFIX/venv-comfy"
  VIRTUAL_ENV="$PREFIX/venv-comfy" uv pip install -q torch==$TORCH_VER torchvision torchaudio --index-url "$TORCH_INDEX"
  VIRTUAL_ENV="$PREFIX/venv-comfy" uv pip install -q -r "$PREFIX/ComfyUI/requirements.txt" $COMMON requests websocket-client
  echo "comfy env: $PREFIX/venv-comfy, ComfyUI $(git -C "$PREFIX/ComfyUI" rev-parse HEAD)"
  ;;
ming)
  [ -d "$PREFIX/Ming-Image" ] || git clone -q https://github.com/inclusionAI/Ming-Image.git "$PREFIX/Ming-Image"
  [ -n "$MING_COMMIT" ] && git -C "$PREFIX/Ming-Image" checkout -q "$MING_COMMIT"
  uv venv -q -p 3.12 "$PREFIX/venv-ming"
  VIRTUAL_ENV="$PREFIX/venv-ming" uv pip install -q torch==$TORCH_VER torchvision --index-url "$TORCH_INDEX"
  VIRTUAL_ENV="$PREFIX/venv-ming" uv pip install -q -r "$PREFIX/Ming-Image/requirements.txt" $COMMON
  echo "ming env: $PREFIX/venv-ming, Ming-Image $(git -C "$PREFIX/Ming-Image" rev-parse HEAD)"
  ;;
*) echo "unknown target $WHAT"; exit 2;;
esac