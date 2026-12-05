#!/usr/bin/env python3
"""Runs the gomodel LLM quality suite against one OpenAI-compatible chat server with lm-evaluation-harness.

Runs inside the scorer venv (lm-eval pinned in requirements.lock). llm/quality/run.py starts the server and calls this.
Every raw API response (content, reasoning, finish_reason, usage) is appended to responses.jsonl.

Answer rules (same for every engine and model):
- The answer is the message `content`. Reasoning the server returns separately (`reasoning_content` / `reasoning`) is not scored.
- If `content` still holds a `<think>...</think>` block, only the text after the last `</think>` is scored.
- A response that stopped at the token budget (finish_reason "length") is scored as an empty answer: the model did not finish.
"""
import argparse
import contextvars
import json
import os
import sys
import time

from lm_eval import simple_evaluate
from lm_eval.api.registry import register_model
from lm_eval.models.openai_completions import LocalChatCompletion
from lm_eval.tasks import TaskManager

_PROMPT = contextvars.ContextVar("gmq_prompt", default=None)
_THINK_END = "</think>"


def answer_from_choice(choice):
    msg = choice.get("message") or {}
    if choice.get("finish_reason") == "length":
        return ""
    content = msg.get("content") or ""
    if _THINK_END in content:
        content = content.split(_THINK_END)[-1]
    return content.strip()


@register_model("gomodel-chat")
class GomodelChat(LocalChatCompletion):
    def __init__(self, raw_log=None, extra_body=None, **kwargs):
        super().__init__(**kwargs)
        self._raw = open(raw_log, "a") if raw_log else None
        self._extra = json.loads(extra_body) if isinstance(extra_body, str) else (extra_body or {})

    def _create_payload(self, messages, generate=False, gen_kwargs=None, seed=1234, eos=None, **kwargs):
        p = super()._create_payload(messages, generate=generate, gen_kwargs=gen_kwargs, seed=seed, eos=eos, **kwargs)
        p["stop"] = [s for s in (p.get("stop") or []) if s] or None
        if p["stop"] is None:
            del p["stop"]
        p.update(self._extra)
        return p

    async def amodel_call(self, session, sem, messages, **kwargs):
        _PROMPT.set(messages)
        return await super().amodel_call(session, sem, messages, **kwargs)

    def parse_generations(self, outputs, **kwargs):
        if not isinstance(outputs, list):
            outputs = [outputs]
        res = []
        for out in outputs:
            if self._raw:
                prompt = _PROMPT.get()
                self._raw.write(json.dumps({"t": time.time(), "prompt": prompt, "response": out}) + "\n")
                self._raw.flush()
            choices = out.get("choices") or [{}]
            res += [answer_from_choice(c) for c in sorted(choices, key=lambda c: c.get("index", 0))]
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--tasks", default="gmq_gsm8k_platinum,gmq_ifeval,gmq_mmlu_pro")
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("--max-tokens", type=int, required=True)
    ap.add_argument("--max-length", type=int, required=True)
    ap.add_argument("--extra-body", default="{}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="debug only: first N items per task")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    tm = TaskManager(include_path=os.path.join(here, "tasks"), include_defaults=False)
    model_args = {"model": "bench", "base_url": a.base_url, "num_concurrent": a.concurrency, "max_retries": 3,
                  "timeout": 7200, "tokenizer_backend": None, "tokenized_requests": False, "max_gen_toks": a.max_tokens,
                  "max_length": a.max_length, "raw_log": os.path.join(a.out, "responses.jsonl"), "extra_body": a.extra_body}
    t0 = time.time()
    res = simple_evaluate(model="gomodel-chat", model_args=model_args, tasks=a.tasks.split(","), task_manager=tm,
                          apply_chat_template=True, log_samples=True, limit=a.limit, bootstrap_iters=1000,
                          random_seed=0, numpy_random_seed=0, torch_random_seed=0, fewshot_random_seed=0)
    wall = time.time() - t0
    samples = res.pop("samples", {})
    with open(os.path.join(a.out, "samples.jsonl"), "w") as f:
        for task, rows in samples.items():
            for r in rows:
                f.write(json.dumps({"task": task, **r}, default=str) + "\n")
    res["gmq_wall_s"] = wall
    with open(os.path.join(a.out, "lm_eval_results.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    print(json.dumps(res["results"], indent=1, default=str))


if __name__ == "__main__":
    sys.exit(main())