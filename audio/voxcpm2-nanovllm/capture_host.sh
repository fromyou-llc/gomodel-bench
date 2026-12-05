#!/usr/bin/env bash
# Records the GPU, power limit, driver, CPU, PCIe link and software versions next to the results.
out="$1"; mkdir -p "$out"
nvidia-smi -q > "$out/nvidia-smi-q.txt" 2>&1 || true
nvidia-smi --query-gpu=name,driver_version,power.limit,power.max_limit,enforced.power.limit,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,clocks.max.sm,memory.total --format=csv > "$out/gpu.csv" 2>&1 || true
lscpu > "$out/lscpu.txt" 2>&1 || true
free -b > "$out/free.txt" 2>&1 || true
uname -a > "$out/uname.txt"
( command -v pip >/dev/null && pip freeze ) > "$out/pip-freeze.txt" 2>&1 || true
for d in stella-imagesr2 audio.cpp; do [ -d "$d/.git" ] && echo "$d $(git -C "$d" rev-parse HEAD)"; done > "$out/git-revs.txt" 2>/dev/null || true
git -C "$(dirname "$0")" rev-parse HEAD > "$out/harness-commit.txt" 2>/dev/null || true