#!/usr/bin/env bash
# One-time setup on a fresh Linux GPU box (tested on nvidia/cuda:12.9.1-cudnn-devel-ubuntu24.04, driver >= 575).
set -euo pipefail
cd "$(dirname "$0")"

NANO_COMMIT=b839543                                      # github.com/a710128/nanovllm-voxcpm
VOXCPM2_REV=7936080b41163874f38610f46f438e2c0757f9fd     # huggingface.co/openbmb/VoxCPM2
FA_WHEEL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.9cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"

export DEBIAN_FRONTEND=noninteractive
export HF_HUB_DISABLE_XET=1   # plain HTTPS downloads; the Xet path stalled mid-file on a test host
apt-get update -qq
apt-get install -y -qq git python3-venv python3-dev build-essential ffmpeg libsndfile1 >/dev/null

python3 -m venv .venv
. .venv/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install -q "$FA_WHEEL" "torchcodec==0.8.1" "huggingface_hub[cli]" nvidia-ml-py==13.615.71
if [ ! -d nanovllm-voxcpm ]; then git clone -q https://github.com/a710128/nanovllm-voxcpm; fi
git -C nanovllm-voxcpm checkout -q "$NANO_COMMIT"
pip install -q ./nanovllm-voxcpm

hf download openbmb/VoxCPM2 --revision "$VOXCPM2_REV" --local-dir ./VoxCPM2 >/dev/null
echo "setup done"