# gomodel-bench

The measurement harness behind [gomodel.ai](https://gomodel.ai): every timed row on the site that shows a reproduce command was produced by a script in this repository, on a single rented GPU, with public weights and public engines pinned to exact revisions.

## Rules every script follows

- One GPU, one process under test. The script records `nvidia-smi -q` (GPU model, power limit, clocks, driver), the CPU, the engine version/commit and the weights revision next to the results.
- Warm speed is the median of the timed repeats after warm-up runs; warm-up runs are never timed.
- Peak memory is the device peak sampled from NVML during the timed runs (`used` memory, GiB = 2^30 bytes), not an allocator figure.
- Start times are reported with their exact scope (process start to first output, engine init, model load); they are never mixed.
- Results are written as JSON (`results/*.json`) with every raw sample, so a reader can recompute every number.

## Layout

- `common/`: GPU/host capture, NVML memory sampler, result schema.
- `llm/`, `image/`, `video/`, `audio/`, `upscale/`: one runner per engine, each with its own README and exact command.

## Licence

Apache-2.0. Model weights and engines keep their own licences.