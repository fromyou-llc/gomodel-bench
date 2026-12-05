#!/usr/bin/env bash
# Records the GPU, power limit, driver, CPU, PCIe link and software versions next to the results.
out="$1"; mkdir -p "$out"
nvidia-smi -q > "$out/nvidia-smi-q.txt" 2>&1 || true
nvidia-smi --query-gpu=name,driver_version,power.limit,power.max_limit,enforced.power.limit,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,clocks.max.sm,memory.total --format=csv > "$out/gpu.csv" 2>&1 || true
lscpu > "$out/lscpu.txt" 2>&1 || true
free -b > "$out/free.txt" 2>&1 || true
uname -a > "$out/uname.txt"
for v in /opt/gmb/venv-diffusers /opt/gmb/venv-comfy; do
  [ -x "$v/bin/python" ] && VIRTUAL_ENV="$v" uv pip freeze > "$out/pip-freeze-$(basename "$v").txt" 2>&1 || true
done
for d in /opt/gmb/ComfyUI; do [ -d "$d/.git" ] && echo "$d $(git -C "$d" rev-parse HEAD) $(git -C "$d" describe --tags 2>/dev/null)"; done > "$out/git-revs.txt" 2>/dev/null || true
git -C "$(dirname "$0")" rev-parse HEAD > "$out/harness-commit.txt" 2>/dev/null || true