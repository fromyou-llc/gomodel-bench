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

## Run one row

On a rented single RTX 5090 (we used Vast.ai) with the image `vllm/vllm-openai:nightly-f8d35134050854e7f3fabae9d16a070d98132e05`, about 400 GB of disk:

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout <commit>
python3 llm/bench.py --list
python3 llm/bench.py --config qwen3.8-27b.llamacpp.unsloth-ud-q4_k_m
```

`--prefetch` downloads the engine and weights for a config without running it. Record the power limit you ran at (`nvidia-smi --query-gpu=power.limit --format=csv`); it is also in `result.json`.