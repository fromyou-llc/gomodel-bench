# LLM quality suite (gomodel-llm-quality-v1)

`run.py` starts the same server engine, weights and quant as a speed config in [`../configs.json`](../configs.json) (llama.cpp b13007 release archive / the PrismML fork, or vLLM nightly `f8d3513` from the pinned image, weights pinned to a commit) and scores it on a fixed public task suite with [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 0.4.13 over the server's OpenAI-compatible `/v1/chat/completions` API. Every model and engine gets exactly the same prompts, budget and scoring, so the figure compares across rows.

```bash
git clone https://github.com/fromyou-llc/gomodel-bench && cd gomodel-bench && git checkout <commit>
python3 llm/quality/run.py --config ornith-1.5-9b.vllm.official-nvfp4
```

Same machine setup as the speed runs (`llm/README.md`): one RTX 5090, the vLLM image `vllm/vllm-openai:nightly-f8d35134050854e7f3fabae9d16a070d98132e05`, weights and engines downloaded by `../bench.py`. The scorer goes in its own venv (`~/.cache/gomodel-bench/lmeval-venv-0.4.13`) built by `uv` from the hash-pinned [`requirements.lock`](requirements.lock), so it never touches the engine's Python. Output: `llm/quality/results/<config>/<utc-stamp>-<host>/` with `quality.json` (scores, per-task response statistics, server command, host), `lm_eval_results.json`, `samples.jsonl` (every prompt, answer and per-item score), `responses.jsonl` (every raw API response including the model's reasoning, `finish_reason` and token usage), `server.log`, `lm_eval.log`.

## Tasks

All three are lm-eval tasks defined in [`tasks/`](tasks) (`--include_path`), over fixed item subsets in [`tasks/subsets.json`](tasks/subsets.json) (built once by [`make_subsets.py`](make_subsets.py): datasets pinned to a revision, `random.Random(20261205)`, each item's text hash checked at load).

| task | dataset (revision) | items | prompt | score |
|---|---|---|---|---|
| GSM8K-Platinum | `madrylab/gsm8k-platinum` test (`e762492`) | 150 of 1209 | lm-eval's `gsm8k_platinum_cot_llama` instruction, zero-shot | the number after the last "The final answer is" (else the last number in the answer), compared numerically with the reference, so `$27.00` = 27 |
| IFEval | `google/IFEval` (`966cd89`) | 150 of 541 | the IFEval prompt | `prompt_level_strict_acc`: every instruction in the prompt followed |
| MMLU-Pro | `TIGER-Lab/MMLU-Pro` test (`b189ec7`) | 140 (10 per subject × 14) of 12032, prompts ≤ 2800 characters | lm-eval's `mmlu_pro` description + question, zero-shot chain of thought | MMLU-Pro's own extraction (`the answer is (X)`, then `Answer: X`, then the last standalone letter), after removing markdown asterisks |

Why not lm-eval's stock filters for GSM8K and MMLU-Pro: they are string matches built for base-model few-shot output. On chat models they mark right answers wrong for formatting alone (`$27.00` vs `27`; `**Answer: (G)**` has no "answer is"), which moved gpt-oss-20b's MMLU-Pro from 68% to 24%. The task YAMLs (version 1.1) score with `tasks/gmq_utils.py` instead; lm-eval still runs the tasks, builds the prompts, calls the server and aggregates. IFEval uses lm-eval's own IFEval scorer unchanged. [`rescore.py`](rescore.py) applies the current scoring to a run's saved answers (`samples.jsonl`) without calling the model again.

**Overall** = unweighted mean of the three task scores, in percent. With 140–150 items per task the 95% interval is about ±7 points per task and about ±4 points on the mean; read differences smaller than that as ties.

## Generation and answer rules (identical for every row)

- One user message with the task prompt, no system prompt; the server applies the model's own chat template.
- **Thinking mode: each model's default, as its own chat template sets it.** No `reasoning_effort` is sent. A model whose template thinks by default (Qwen3.x/Qwen4, Ornith, KAT-Coder, MiniCPM5, Nemotron 3.5 Lightning and Bolt 74B, LFM3, MiMo, Ternary-Bonsai, Inkling at its default effort, gpt-oss at "medium", Muse-Glimmer at its default strength) thinks; one whose template defaults thinking off (Gemma 4, MiniCPM-V 4.7, Nemotron 3.5 Bolt E4B) doesn't. llama.cpp passes `enable_thinking=true` to every template unless told otherwise, which would turn thinking on for those three, so for them every request carries `chat_template_kwargs: {"enable_thinking": false}` on both engines (on vLLM that is the template default already). The list is `chat_template_kwargs` in [`suite.json`](suite.json).
- Greedy (`temperature 0`), `max_tokens 7168`, `repetition_penalty 1.0` / `repeat_penalty 1.0`, `presence_penalty 0`, `frequency_penalty 0`, no stop strings.
- The scored answer is the message `content`. Reasoning the server returns separately (`reasoning_content` / `reasoning`) is not scored; if `content` still contains a `</think>`, only the text after the last one is scored.
- **A response cut off at the 7168-token budget (`finish_reason: "length"`) scores as an empty answer.** Thinking tokens count toward the budget, so a model that can't finish in time loses the item. `quality.json` reports how many responses hit the budget per task.

## Server settings (only these differ from the speed config)

- **llama.cpp:** the speed config's arguments with `-np` set to floor(`-c` / 8192), so each slot holds at least 8192 tokens with the same KV memory as the speed run (`-c 32768 -np 4`; the Ripple `ctx20480` config runs `-np 2`). Concurrency = number of slots. llama.cpp's default `--reasoning-format` separates the reasoning.
- **vLLM:** the speed config's arguments with `--max-model-len 8192` instead of 4096 (same `--gpu-memory-utilization`, `--max-num-seqs 16`), plus a `--reasoning-parser` where the model's thinking would otherwise end up in the answer: the one the model card gives (`qwen3`, `nemotron_v3`) or the one vLLM ships for the model (`inkling`, whose thinking markers are special tokens that vLLM strips from plain output); see [`suite.json`](suite.json). gpt-oss's harmony output is always parsed by vLLM. Models whose `<think>`/`</think>` are ordinary text tokens (Flint, MiniCPM5-2B) need no parser: the scorer drops everything up to the last `</think>`. Concurrency 16.
- Concurrency and slot count change only scheduling, not the decoding rule; batched greedy decoding is not bit-identical between runs on either engine, which is measured in the batch's repeat runs.

All settings live in [`suite.json`](suite.json); `run.py --list` prints the exact server arguments per config.