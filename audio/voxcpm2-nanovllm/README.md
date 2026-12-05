# VoxCPM2 on Nano-vLLM-VoxCPM

Workload `voxcpm2-nanovllm-c1`: the engine's own benchmark, `benchmark/bench_inference.py`, with the settings of its README's RTX 4090 reference table (short prompt "Hello world.", concurrency 1, 1 warm-up + 5 measured iterations, `gpu_memory_utilization=0.8`), plus seed 42. Speed is the benchmark's `RTF_per_req_mean`: the mean over requests of (wall time − time to first byte) / audio seconds, so it excludes the first byte; TTFB p50 is reported beside it. The command runs three times in fresh processes and the row uses the median. Peak memory is NVML device `used` over the whole process; nano-vLLM reserves KV cache up to 80% of the card, so this peak shows the reservation, not what the model strictly needs.

| Code | Weights |
|---|---|
| `github.com/a710128/nanovllm-voxcpm@b839543`, PyTorch 2.9.1+cu128, flash-attn 2.8.3 (prebuilt wheel), torchcodec 0.8.1 | `openbmb/VoxCPM2@7936080` |

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench/audio/voxcpm2-nanovllm
./setup.sh
./run_all.sh    # results/c1_run{1,2,3}.json (every iteration), results/summary.{txt,json}
```