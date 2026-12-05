#!/usr/bin/env bash
# Times every engine x workload in a fresh process, then summarizes. Results land in ./results.
set -euo pipefail
cd "$(dirname "$0")"
. .venv/bin/activate
mkdir -p results outputs
./capture_host.sh results/host
# PyTorch's own cuDNN must win over the system cuDNN that stella-imagesr2 links against
TORCH_CUDNN="$(python -c 'import nvidia.cudnn, os; print(os.path.join(list(nvidia.cudnn.__path__)[0], "lib"))')"
for eng in ${ENGINES:-official stella-original stella-fast}; do
  for wl in ${WORKLOADS:-2k-square 2k-portrait 4k-square 4k-portrait}; do
    if [ "$eng" = official ]; then LDP="$TORCH_CUDNN"; else LDP=""; fi
    LD_LIBRARY_PATH="$LDP" python bench_sr2.py --engine "$eng" --workload "$wl" --warmup 2 --runs 5 \
      --out "results/${eng}_${wl}.json" --save-output "outputs/${eng}_${wl}.npy" 2>&1 | tail -1
  done
done
python summarize.py results outputs | tee results/summary.txt