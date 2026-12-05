#!/usr/bin/env bash
# One-time setup on a fresh Linux GPU box (tested on nvidia/cuda:12.9.1-cudnn-devel-ubuntu24.04, driver >= 580).
set -euo pipefail
cd "$(dirname "$0")"

AUDIOCPP_COMMIT=6f2aa494b0a129401d0b853b51b318d697c8e9b3         # github.com/0xShug0/audio.cpp
GGUF_REV=16ebc99233e394fdb673ca1de94f1c81b560b5a0                # huggingface.co/audio-cpp/Magenta-RealTime-2-GGUF
MRT_COMMIT=694a545e4ba0b88bf1150137b129582166d3e07f              # github.com/magenta/magenta-realtime
MRT_WEIGHTS_REV=010aa0dcb0dfd27b24f0ad07b4dad63e8f9521cc         # huggingface.co/google/magenta-realtime-2

export DEBIAN_FRONTEND=noninteractive
export HF_HUB_DISABLE_XET=1   # plain HTTPS downloads; the Xet path stalled mid-file on a test host
apt-get update -qq
apt-get install -y -qq git cmake ninja-build python3-venv python3-dev build-essential libsndfile1 >/dev/null

# audio.cpp (CUDA, built for the GPU in this box) with the Magenta validation driver: one persistent session, sequential requests
if [ ! -d audio.cpp ]; then git clone -q https://github.com/0xShug0/audio.cpp; fi
git -C audio.cpp checkout -q "$AUDIOCPP_COMMIT"
cmake -S audio.cpp -B audio.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DENGINE_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native -DENGINE_BUILD_MODEL_TESTS=ON \
  -DCUDAToolkit_ROOT=/usr/local/cuda -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc >/dev/null
cmake --build audio.cpp/build --target magenta_validation -j"$(nproc)"

# Official Python system (JAX on CUDA)
python3 -m venv .venv
. .venv/bin/activate
pip install -q --upgrade pip
if [ ! -d magenta-realtime ]; then git clone -q --recurse-submodules https://github.com/magenta/magenta-realtime; fi
git -C magenta-realtime checkout -q "$MRT_COMMIT" && git -C magenta-realtime submodule update -q --init --recursive
pip install -q "./magenta-realtime[jax]" "jax[cuda13]==0.12.1" "flax==0.12.12" "huggingface_hub[cli]" nvidia-ml-py==13.615.71

hf download audio-cpp/Magenta-RealTime-2-GGUF magenta-rt2-base-f16.gguf magenta-rt2-base-q8_0.gguf \
  --revision "$GGUF_REV" --local-dir ./gguf >/dev/null
hf download google/magenta-realtime-2 --revision "$MRT_WEIGHTS_REV" --local-dir ./mrt-home \
  --include "checkpoints/mrt2_base.safetensors" --include "resources/musiccoca/*" \
  --include "resources/spectrostream/*.safetensors" >/dev/null
echo "setup done"