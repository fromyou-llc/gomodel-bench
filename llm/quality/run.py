#!/usr/bin/env python3
"""gomodel-bench LLM quality runner: one config -> the same server engine the speed rows use -> the quality suite.

Stdlib only (like ../bench.py, which it imports to start the pinned server). The scorer, lm-evaluation-harness 0.4.13,
runs in its own venv built from requirements.lock with uv, so it never touches the engine's Python environment.

Usage:  python3 llm/quality/run.py --config <config-id> [--out llm/quality/results] [--tasks gmq_gsm8k_platinum,...]
        python3 llm/quality/run.py --list
See suite.json for every setting and README.md for the rules.
"""
import argparse, copy, hashlib, json, os, socket, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import bench  # noqa: E402

SUITE = json.load(open(os.path.join(HERE, "suite.json")))
VENV = os.environ.get("GMQ_VENV", os.path.join(bench.HOME, "lmeval-venv-0.4.13"))


def log(*a):
    bench.log("[quality]", *a)


def ensure_venv():
    py = os.path.join(VENV, "bin", "python")
    lock = os.path.join(HERE, "requirements.lock")
    stamp = os.path.join(VENV, ".lock-sha256")
    want = hashlib.sha256(open(lock, "rb").read()).hexdigest()
    if os.path.exists(py) and os.path.exists(stamp) and open(stamp).read() == want:
        return py
    uv = subprocess.run(["sh", "-c", "command -v uv"], capture_output=True, text=True).stdout.strip()
    if not uv:
        bench.sh([sys.executable, "-m", "pip", "install", "-q", "uv==" + SUITE["scorer"]["uv"]], check=True)
        uv_cmd = [sys.executable, "-m", "uv"]
    else:
        uv_cmd = [uv]
    log("building scorer venv", VENV)
    # A clean uv environment: engine images (e.g. vLLM's) set UV_OVERRIDE / UV_INDEX_STRATEGY for their own packages.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("UV_", "PIP_"))}
    for cmd in (uv_cmd + ["venv", "-q", "--no-config", "--python", "3.12", "--clear", VENV],
                uv_cmd + ["pip", "install", "-q", "--no-config", "--python", py, "--require-hashes", "-r", lock]):
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if p.returncode != 0:
            raise RuntimeError(f"{cmd} failed: {p.stderr[-2000:]}")
    open(stamp, "w").write(want)
    return py


def quality_config(cfg):
    """The speed config with only the changes suite.json names."""
    q = copy.deepcopy(cfg)
    args = q["engine_args"]
    kind = q["engine"]["kind"]
    per_seq = SUITE["generation"]["context_per_sequence"]
    if kind == "llama.cpp":
        c = int(args[args.index("-c") + 1])
        np_ = c // per_seq  # every slot gets c / np >= per_seq tokens
        if np_ < 1:
            raise RuntimeError(f"-c {c} is below {per_seq}")
        args[args.index("-np") + 1] = str(np_)
        conc = np_
    elif kind == "vllm":
        args[args.index("--max-model-len") + 1] = str(per_seq)
        parser = SUITE["vllm_reasoning_parser"].get(cfg["model"])
        if parser:
            args += ["--reasoning-parser", parser]
        conc = int(args[args.index("--max-num-seqs") + 1])
    else:
        raise RuntimeError("unsupported engine " + kind)
    return q, conc


def extra_body(cfg):
    """Request fields every call carries: the fixed sampling settings, plus the model's own thinking default where llama.cpp
    would otherwise override it (suite.json chat_template_kwargs)."""
    extra = dict(SUITE["generation"]["extra_body"])
    if cfg["model"] in SUITE.get("chat_template_kwargs", {}):
        extra["chat_template_kwargs"] = SUITE["chat_template_kwargs"][cfg["model"]]
    return extra


def probe(port, cfg):
    body = {"model": "bench", "messages": [{"role": "user", "content": "What is 17 + 25? Reply with just the number."}],
            "max_tokens": 512, "temperature": 0.0, **extra_body(cfg)}
    st, r = bench.http_json(port, "/v1/chat/completions", body, timeout=600)
    return {"status": st, "request": body, "response": r}


def _first_str(x):
    while isinstance(x, (list, tuple)) and x:
        x = x[0]
    return x if isinstance(x, str) else json.dumps(x)


def summarize(outdir):
    res = json.load(open(os.path.join(outdir, "lm_eval_results.json")))
    by_prompt = {}
    stats = {}
    for line in open(os.path.join(outdir, "samples.jsonl")):
        s = json.loads(line)
        by_prompt[_first_str(s["arguments"])] = s["task"]
    for line in open(os.path.join(outdir, "responses.jsonl")):
        r = json.loads(line)
        task = by_prompt.get(_first_str(r["prompt"]))
        st = stats.setdefault(task or "unknown", {"n": 0, "finish_length": 0, "completion_tokens": [], "reasoning_separate": 0,
                                                  "think_tag_in_content": 0, "empty_content": 0})
        ch = (r["response"].get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        st["n"] += 1
        st["finish_length"] += ch.get("finish_reason") == "length"
        u = r["response"].get("usage") or {}
        if u.get("completion_tokens") is not None:
            st["completion_tokens"].append(u["completion_tokens"])
        st["reasoning_separate"] += bool(msg.get("reasoning_content") or msg.get("reasoning"))
        st["think_tag_in_content"] += "</think>" in (msg.get("content") or "")
        st["empty_content"] += not (msg.get("content") or "").strip()
    for st in stats.values():
        ct = st.pop("completion_tokens")
        st["completion_tokens_mean"] = round(statistics.mean(ct), 1) if ct else None
        st["completion_tokens_median"] = statistics.median(ct) if ct else None
        st["completion_tokens_max"] = max(ct) if ct else None
        st["completion_tokens_total"] = sum(ct)
    tasks = {}
    for t in SUITE["tasks"]:
        r = res["results"].get(t["task"])
        if not r:
            continue
        stderr = r.get(t["metric"].replace(",", "_stderr,"))
        tasks[t["task"]] = {"name": t["name"], "n": r.get("sample_len"), "metric": t["metric"],
                            "score_pct": round(100 * r[t["metric"]], 2),
                            "stderr_pct": round(100 * stderr, 2) if isinstance(stderr, (int, float)) else None,
                            "all_metrics": {k: v for k, v in r.items() if k not in ("name", "alias")},
                            "responses": stats.get(t["task"])}
    overall = round(statistics.mean(v["score_pct"] for v in tasks.values()), 2) if len(tasks) == len(SUITE["tasks"]) else None
    return {"overall_pct": overall, "tasks": tasks, "unmatched_responses": stats.get("unknown"), "lm_eval_wall_s": res.get("gmq_wall_s")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--configs", default=os.path.join(os.path.dirname(HERE), "configs.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--tasks", default=",".join(t["task"] for t in SUITE["tasks"]))
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    configs = {c["id"]: c for c in json.load(open(a.configs))["configs"] if c.get("mode") != "llama-bench"}
    if a.list or not a.config:
        for k, c in configs.items():
            q, conc = quality_config(c)
            print(k, "|", c["engine"]["kind"], "|", " ".join(q["engine_args"]), "| concurrency", conc)
        return 0
    cfg, conc = quality_config(configs[a.config])
    per_seq = SUITE["generation"]["context_per_sequence"]
    py = ensure_venv()
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    outdir = os.path.join(a.out, cfg["id"], stamp + "-" + socket.gethostname())
    os.makedirs(outdir, exist_ok=True)
    result = {"schema": "gomodel-bench/llm-quality/1", "suite": SUITE["suite"], "config_id": cfg["id"], "config": cfg,
              "concurrency": conc, "tasks_run": a.tasks.split(","), "started_utc": stamp,
              "harness_commit": bench.sh("git -C " + HERE + " rev-parse HEAD") or None,
              "harness_dirty": bool(bench.sh("git -C " + os.path.dirname(HERE) + " status --porcelain -- .")),
              "host": bench.capture_host(outdir), "suite_settings": SUITE}
    result["scorer_freeze"] = bench.sh(["sh", "-c", f"{VENV}/bin/python -m pip freeze 2>/dev/null || uv pip freeze --python {py}"])
    try:
        if cfg["engine"]["kind"] == "vllm":
            with open(os.path.join(outdir, "pip-freeze.txt"), "w") as f:
                f.write(bench.sh([sys.executable, "-m", "pip", "freeze"]))
    except Exception:
        pass
    logf = open(os.path.join(outdir, "server.log"), "w")
    p = None
    try:
        p, info = bench.start_server(cfg, a.port, logf)
        result["engine"] = info
        result["probe"] = probe(a.port, cfg)
        log("probe:", json.dumps(result["probe"]["response"])[:600])
        cmd = [py, os.path.join(HERE, "lmeval_driver.py"), "--base-url", f"http://127.0.0.1:{a.port}/v1/chat/completions",
               "--tasks", a.tasks, "--concurrency", str(conc), "--max-tokens", str(SUITE["generation"]["max_tokens"]), "--max-length", str(per_seq),
               "--extra-body", json.dumps(extra_body(cfg)), "--out", outdir]
        result["scorer_cmd"] = cmd
        log("scorer:", " ".join(cmd))
        t0 = time.time()
        with open(os.path.join(outdir, "lm_eval.log"), "w") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
        result["scorer_wall_s"] = round(time.time() - t0, 1)
        if rc != 0:
            raise RuntimeError(f"scorer exited {rc}; see lm_eval.log")
        result["quality"] = summarize(outdir)
        log("overall", result["quality"]["overall_pct"], {k: v["score_pct"] for k, v in result["quality"]["tasks"].items()})
    except Exception as e:
        result["error"] = repr(e)
        log("FAILED:", repr(e))
    finally:
        if p:
            bench.stop_server(p)
        logf.close()
        result["finished_utc"] = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        with open(os.path.join(outdir, "quality.json"), "w") as f:
            json.dump(result, f, indent=1)
        log("wrote", os.path.join(outdir, "quality.json"))
    return 0 if "error" not in result else 1


if __name__ == "__main__":
    sys.exit(main())