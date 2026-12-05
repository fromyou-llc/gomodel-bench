#!/usr/bin/env bash
# One-time setup on a fresh Linux GPU box (tested on nvidia/cuda:12.9.1-cudnn-devel-ubuntu24.04, driver >= 580).
set -euo pipefail
cd "$(dirname "$0")"

STELLA_COMMIT=a2f26c99a25e50063b80aec1c64681de9ba2f6b2           # github.com/stella-sh/stella-imagesr2
STELLA_WEIGHTS_REV=a0b6b40aaf1e0843ca596d690515d83cae47885d      # huggingface.co/stella-sh/stella-imagesr2
OFFICIAL_REV=124c46dec91d01085e2f13cb791bb8ca04ff5722            # huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0
KISR_WHEEL="https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF/resolve/a7404c7cee2ea0d3dc216dd181102543dc906f5c/python/kandinsky_image_sr-1.1.1-py3-none-any.whl"

export DEBIAN_FRONTEND=noninteractive
export HF_HUB_DISABLE_XET=1   # plain HTTPS downloads; the Xet path stalled mid-file on a test host
apt-get update -qq
apt-get install -y -qq git cmake ninja-build python3-venv python3-dev build-essential \
  libwebp-dev libwebp7 libjpeg-dev libpng-dev pciutils pkg-config >/dev/null
# stella-imagesr2 uses the cuDNN SDPA backend descriptors (absent in 9.10); its exact plan pins target this cuDNN
apt-get install -y -qq --allow-change-held-packages libcudnn9-cuda-12=9.29.0.40-1 \
  libcudnn9-dev-cuda-12=9.29.0.40-1 libcudnn9-headers-cuda-12=9.29.0.40-1 >/dev/null

python3 -m venv .venv
. .venv/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install -q "kandinsky-image-sr @ ${KISR_WHEEL}" nvidia-ml-py==13.615.71 scikit-image==0.25.2 \
  pillow numpy "huggingface_hub[cli]"

if [ ! -d stella-imagesr2 ]; then git clone -q https://github.com/stella-sh/stella-imagesr2; fi
git -C stella-imagesr2 checkout -q "$STELLA_COMMIT"
cmake -S stella-imagesr2 -B stella-imagesr2/build -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build stella-imagesr2/build -j"$(nproc)"

hf download stella-sh/stella-imagesr2 --revision "$STELLA_WEIGHTS_REV" --local-dir ./weights >/dev/null
hf download kandinskylab/Kandinsky-ImageSR-2.0 --revision "$OFFICIAL_REV" >/dev/null
echo "setup done"