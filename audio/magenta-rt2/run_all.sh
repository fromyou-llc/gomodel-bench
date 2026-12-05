#!/usr/bin/env bash
# Workload magenta-rt2-offline-base: one persistent session, 8 host threads, a 2 s warm-up request, then
# four 30 s requests (three styles, then the first style again). RTF = mean over the four of wall / audio seconds,
# including style conditioning. Device memory peak: NVML over the whole process (model preparation + generation).
set -euo pipefail
cd "$(dirname "$0")"
. .venv/bin/activate
mkdir -p results
./capture_host.sh results/host
for q in ${QUANTS:-f16 q8_0}; do
  python nvml_peak.py --out "results/audiocpp-${q}_vram.json" -- \
    "$PWD/audio.cpp/build/bin/magenta_validation" "$PWD/gguf/magenta-rt2-base-${q}.gguf" cuda offline \
    "$PWD/cases.json" "$PWD/results/audiocpp-${q}" --log "$PWD/results/audiocpp-${q}.log"
done
if [ "${OFFICIAL:-1}" = 1 ]; then
  # without this JAX reserves 75% of the card up front and the NVML peak says nothing about the model
  XLA_PYTHON_CLIENT_PREALLOCATE=false python nvml_peak.py --out results/official_vram.json -- \
    python audio.cpp/tests/magenta_realtime_2/benchmark.py --source "$PWD/mrt-home" --variant base \
    --cases "$PWD/cases.json" --output "$PWD/results/official" --log "$PWD/results/official.log" --threads 8
fi
python summarize.py results | tee results/summary.txt