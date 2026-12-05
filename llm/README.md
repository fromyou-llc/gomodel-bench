# LLM runner

`bench.py` starts one server engine on one GPU, sends fixed-length streamed requests to it over its OpenAI-compatible `/v1/completions` API, samples device memory with NVML (`nvidia-smi -lms 100`) and writes every raw sample to `results/<config>/<utc-stamp>-<host>/result.json` (plus `server.log`, `nvidia-smi-q.txt`, `pip-freeze.txt` for Python engines).

It is Python standard library only. Every engine, weights file and prompt is pinned in [`configs.json`](configs.json):

- llama.cpp: the official release archive (`b13007`, CUDA 13.5 build plus its cudart archive) or the PrismML fork release (`prism-b12303-ba8becb`, CUDA 13.3 build), downloaded and sha256-checked by the script.
- vLLM: the nightly image `vllm/vllm-openai:nightly-f8d35134050854e7f3fabae9d16a070d98132e05` (digest `sha256:09d9f53e02bfa19a8148f4e136f4e7259d03daedef860bbaaddea25bd7e2b099`). The script refuses to run a vLLM config if the installed version differs.
- Weights: a Hugging Face repo at a fixed commit (and, for GGUF, the exact file).

## Workloads

| id | streams | prompt | output |
|---|---|---|---|
| `llm-b1-in1024-out256` | 1 | 1024 tokens | 256 tokens |
| `llm-c16-in1024-out256` | 16 at once | 1024 tokens each | 256 tokens each |

- Prompts are non-overlapping 1024-token windows of *Pride and Prejudice* (Project Gutenberg #1342, body text only, [`prompts/pride-and-prejudice.txt`](prompts/pride-and-prejudice.txt), sha256 checked), tokenized by the server under test and sent as token ids, so every engine that shares a tokenizer gets the same tokens. No chat template. Every request has a different window, so no prefix-cache hits; llama.cpp also gets `cache_prompt: false`.
- `temperature: 0` (greedy), `ignore_eos: true`, `max_tokens: 256`; the run checks every response reports exactly 256 completion tokens.
- `llm-b1`: 2 warm-up requests, then 5 timed (`--repeats`). Decode tok/s = (completion tokens − 1) / (last streamed token time − first streamed token time); TTFT = request send → first streamed token. Reported values are medians of the timed requests.
- `llm-c16`: 1 warm-up round of 16, then 5 timed rounds. Aggregate output tok/s = all output tokens in the round / (last response end − first request send). Reported value is the median round.
- Peak memory: highest `memory.used` sampled (100 ms) on the device during the timed requests of that workload, in GiB (2^30). For vLLM this includes the KV-cache pool it reserves up front (`--gpu-memory-utilization 0.90`), so it is the memory the configuration takes, not the minimum the model needs.
- `server_ready_s` is process start → `/v1/models` answering with weights already on local disk: engine init + model load, not a cold start.

`llama-bench` configs (`mode: llama-bench`) run the publisher's own `llama-bench` settings instead (synthetic tokens, `-p 2048 -n 128 -r 5`), only to compare with a publisher's table.

## Engine settings and why

- llama.cpp server: `-ngl 999 -fa on -np 16 -c 32768 --fit off` (16 slots of 2048 tokens each, all layers on the GPU). `--fit off` matters: from b12xxx, llama.cpp's default `--fit on` quietly changes any argument you didn't set (context, batch, offload) so the model fits free memory, which makes runs on two machines differ for reasons that aren't in the command. With it off, a config that doesn't fit fails loudly instead. The one exception is `ripple-65b-preview` AD-IQ2_S, which runs at `-c 20480` because its KV cache at 32768 doesn't fit 32 GB (the config id says `ctx20480`).
- vLLM: `--max-model-len 4096 --gpu-memory-utilization 0.90 --max-num-seqs 16`. `--max-num-seqs 16` matches the c16 workload and is needed for hybrid Mamba models (Qwen3.8), whose default of 256 sequences asks for more Mamba state blocks than fit. `qwen3.8-27b.vllm.official-fp8` uses `0.96` and still doesn't fit (see below).

## What we found

- **The host CPU matters for llama.cpp's server, not for the GPU.** Across our machines (same 575 W RTX 5090, same driver family), vLLM rows and pure-GPU `llama-bench` rows agreed within a few percent, but llama.cpp server rows differed by 5–18% at batch 1 and by up to 2.5× at concurrency 16. llama.cpp samples tokens and runs its slot loop on one host thread; a fast desktop CPU (Ryzen 9950X/7900) keeps up, a cgroup-throttled share of a server CPU doesn't. Each run folder keeps `nvidia-smi -q` (the GPU's maximum clocks); note your host CPU (`lscpu`) next to it and compare like with like.
- **Qwen4-35B-A3B** keeps a ~20B-parameter n-gram embedding table that llama.cpp holds in host RAM (the BF16 GGUF is 112 GB); only ~22 GiB lands on the GPU at Q4_K_M. That makes it the most host-sensitive model here. There is no published 4-bit vLLM checkpoint for it, and the official FP8 (60 GB) doesn't fit 32 GB.
- **Didn't fit or didn't run** (recorded, not retried):
  - `qwen3.8-27b.vllm.official-fp8` (30.9 GB of weights): vLLM finds no memory left for the KV cache even at `--gpu-memory-utilization 0.96`.
  - `nemotron-3.5-bolt-74b-a9b-24gb.vllm.*`: this vLLM build doesn't know the `nemotron_h_puzzle` model type.
  - Qwen3.8-Flash-Next (smallest GGUF 66.4 GB), DeepSeek-V4.1-Flash-1017 (smallest GGUF 233 GB) and Ergo (smallest GGUF 368 GB) don't fit one 32 GB card in any published quant.
- Quality is measured separately by [`quality/`](quality/README.md): the same engines, weights and quants, one fixed public task suite (GSM8K-Platinum, IFEval, MMLU-Pro subsets) scored with lm-evaluation-harness through each server's chat API.

## 24 GB cards (RTX 4090, RTX 3090)

The same configs run unchanged on 24 GB cards when they fit. For the ones that come close to or go over 24 GB at `-c 32768`, `configs.json` has `.ctx20480` variants: the same weights with `-c 20480`, which still gives each of the 16 slots 1280 tokens, enough for the 1024 + 256 workload. Some AWQ vLLM configs also have `.gmu095` variants (`--gpu-memory-utilization 0.95`). These are the settings people use to fit these models on 24 GB cards, and the config id says which one ran. NVFP4 checkpoints need Blackwell tensor cores in vLLM. FP8 needs Ada or newer, so it can't run on a 3090.

## Run one row

On a rented single RTX 5090 (we used Vast.ai) with the image `vllm/vllm-openai:nightly-f8d35134050854e7f3fabae9d16a070d98132e05`, about 400 GB of disk:

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout 262140c148e898a483822bcb5f730ce9f0ce52ef
python3 llm/bench.py --list
python3 llm/bench.py --config qwen3.8-27b.llamacpp.unsloth-ud-q4_k_m
```

`--prefetch` downloads the engine and weights for a config without running it. Record the power limit you ran at (`nvidia-smi --query-gpu=power.limit --format=csv`); it is also in `result.json`.