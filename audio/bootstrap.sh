#!/usr/bin/env bash
# One-time host setup on a fresh Ubuntu 24.04 + CUDA 12.8 devel image (nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04).
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq git git-lfs curl ca-certificates ffmpeg libsndfile1 build-essential cmake ninja-build python3 python3-venv python3-dev pkg-config libssl-dev espeak-ng >/dev/null
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/0.9.17/install.sh | sh
mkdir -p /opt/gmb/venvs /opt/gmb/src
echo "bootstrap ok"