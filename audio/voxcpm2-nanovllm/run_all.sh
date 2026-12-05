#!/usr/bin/env bash
# Workload voxcpm2-nanovllm-c1: the publisher's own benchmark (benchmark/bench_inference.py), short prompt
# ("Hello world."), concurrency 1, 1 warm-up + 5 measured iterations, gpu_memory_utilization 0.8 as in its README
# table, seed 42. Run three times in fresh processes; NVML device peak over each whole process.
set -euo pipefail
cd "$(dirname "$0")"
. .venv/bin/activate
mkdir -p results
./capture_host.sh results/host
for i in 1 2 3; do
  python nvml_peak.py --out "results/c1_run${i}_vram.json" -- \
    python nanovllm-voxcpm/benchmark/bench_inference.py --model "$PWD/VoxCPM2" --devices 0 --concurrency 1 \
    --warmup 1 --iters 5 --gpu-memory-utilization 0.8 --seed 42 --json-out "results/c1_run${i}.json" \
    > "results/c1_run${i}.log" 2>&1
done
python summarize.py results | tee results/summary.txt