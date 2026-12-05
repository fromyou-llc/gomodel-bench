#!/usr/bin/env bash
# gomodel-bench/video/setup.sh <diffusers|ltx|sdcpp> [prefix=/opt/gmb]
# Builds one pinned environment on an Ubuntu 24.04 host with an NVIDIA driver (tested image:
# nvidia/cuda:13.2.1-devel-ubuntu24.04). Every engine is pinned to the revision below.
set -euo pipefail
WHAT=${1:?diffusers|ltx|sdcpp}
PREFIX=${2:-/opt/gmb}
HERE=$(cd "$(dirname "$0")" && pwd)

DIFFUSERS_COMMIT=f982295e2833b737f19b48de06cf1311aafb7462
LTX_TAG=v1.6.3                      # Lightricks/LTX-2, commit c3a7efb18256cba2d76cc32f5b47811d7c9ad642
SDCPP_COMMIT=${SDCPP_COMMIT:-2759cb05c1ece1408506bcced0f094af9e823e10}
TORCH_INDEX=https://download.pytorch.org/whl/cu132
# GPU arch to build native code for (e.g. 120 = RTX 5090, 89 = RTX 4090, 86 = RTX 3090); default: the first local GPU.
CUDA_ARCH=${CUDA_ARCH:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)}

mkdir -p "$PREFIX"
if ! command -v uv >/dev/null; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi
export PATH="$HOME/.local/bin:$PATH"
if ! command -v ffmpeg >/dev/null || ! command -v cmake >/dev/null || [ ! -f /usr/include/python3.12/Python.h ]; then
  # python3.12-dev: Triton (torch.compile) builds a small C helper against Python.h at run time.
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git ffmpeg build-essential cmake curl jq python3.12-dev >/dev/null
fi

case "$WHAT" in
diffusers)
  uv venv -q -p 3.12 "$PREFIX/venv-diffusers"
  VIRTUAL_ENV="$PREFIX/venv-diffusers" uv pip install -q torch==2.13.0 torchvision --index-url "$TORCH_INDEX"
  VIRTUAL_ENV="$PREFIX/venv-diffusers" uv pip install -q \
    "diffusers @ git+https://github.com/huggingface/diffusers@${DIFFUSERS_COMMIT}" \
    transformers==5.15.0 peft==0.20.0 accelerate==1.14.0 torchao huggingface-hub safetensors av pillow numpy \
    imageio imageio-ffmpeg nvidia-ml-py psutil
  echo "diffusers env: $PREFIX/venv-diffusers"
  ;;
ltx)
  [ -d "$PREFIX/LTX-2" ] || git clone -q https://github.com/Lightricks/LTX-2.git "$PREFIX/LTX-2"
  cd "$PREFIX/LTX-2" && git checkout -q "$LTX_TAG"
  # natten extra = fastest diffusion-VAE backend; kernels group = nvfp4_cpp (NVFP4 needs Blackwell, sm_100+; built only there).
  if [ "$CUDA_ARCH" -ge 100 ]; then
    TORCH_CUDA_ARCH_LIST="${CUDA_ARCH:0:-1}.${CUDA_ARCH: -1}" uv sync -q --extra natten --group kernels
  else
    uv sync -q --extra natten
  fi
  uv pip install -q --python "$PREFIX/LTX-2/.venv/bin/python" nvidia-ml-py psutil
  echo "ltx env: $PREFIX/LTX-2/.venv (commit $(git rev-parse HEAD))"
  ;;
sdcpp)
  [ -d "$PREFIX/stable-diffusion.cpp" ] || git clone -q --recursive https://github.com/leejet/stable-diffusion.cpp "$PREFIX/stable-diffusion.cpp"
  cd "$PREFIX/stable-diffusion.cpp" && git checkout -q "$SDCPP_COMMIT" && git submodule update -q --init --recursive
  cmake -S . -B build -DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" -DCMAKE_BUILD_TYPE=Release >/dev/null
  cmake --build build -j"$(nproc)" --config Release >/dev/null
  echo "sd.cpp: $PREFIX/stable-diffusion.cpp/build/bin/sd-cli"
  ;;
*) echo "unknown target $WHAT"; exit 2;;
esac