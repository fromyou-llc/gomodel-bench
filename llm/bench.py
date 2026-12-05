#!/usr/bin/env python3
"""gomodel-bench LLM runner: one config -> one server engine on one GPU -> timed workloads -> results JSON.

Stdlib only. Needs: python3 >= 3.9, nvidia-smi, and the engine named by the config
(llama.cpp release binaries are downloaded and sha256-checked by this script; vLLM / SGLang
must be the pinned version, e.g. the pinned docker image named in llm/README.md).

Usage:  python3 llm/bench.py --config <config-id> [--out llm/results] [--repeats 5]
        python3 llm/bench.py --list
"""
import argparse, hashlib, http.client, json, os, platform, shutil, signal, socket, statistics, subprocess, sys, tarfile, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.environ.get("GMB_HOME", os.path.expanduser("~/.cache/gomodel-bench"))
CORPUS = os.path.join(HERE, "prompts", "pride-and-prejudice.txt")
CORPUS_SHA256 = "ec5006ab5edb21cf0ee304712665ef03a8a96bc5ef2e8bb70877dca86973d79c"

WORKLOADS = {
    # id: (concurrency, input tokens, output tokens)
    "llm-b1-in1024-out256": (1, 1024, 256),
    "llm-c16-in1024-out256": (16, 1024, 256),
}
WARMUP_B1 = 2          # single-stream warm-up requests (untimed)
WARMUP_C16_ROUNDS = 1  # concurrency-16 warm-up rounds (untimed)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def sh(cmd, check=False, timeout=None):
    p = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"{cmd} failed: {p.stderr[-2000:]}")
    return p.stdout.strip()


def sha256_file(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- host capture
def capture_host(outdir):
    q = ("name,uuid,driver_version,vbios_version,memory.total,power.limit,power.max_limit,power.default_limit,"
         "enforced.power.limit,pcie.link.gen.max,pcie.link.gen.gpumax,pcie.link.gen.hostmax,pcie.link.width.max,clocks.max.sm,clocks.max.mem")
    vals = sh(["nvidia-smi", "-i", "0", f"--query-gpu={q}", "--format=csv,noheader,nounits"]).split(", ")
    gpu = dict(zip(q.split(","), vals))
    with open(os.path.join(outdir, "nvidia-smi-q.txt"), "w") as f:
        f.write(sh(["nvidia-smi", "-q", "-i", "0"]))
    cuda = ""
    for line in sh(["nvidia-smi"]).splitlines():
        if "CUDA Version" in line:
            cuda = line.split("CUDA Version:")[1].split("|")[0].strip()
    cpu = ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem_kb = 0
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                mem_kb = int(line.split()[1])
    except OSError:
        pass
    return {
        "gpu": gpu, "cuda_driver_api": cuda, "cpu": cpu, "cpu_threads_visible": os.cpu_count(),
        "ram_total_gib": round(mem_kb / 2**20, 1), "kernel": platform.release(), "python": platform.python_version(),
        "hostname": socket.gethostname(),
        # Vast.ai sets these inside its containers; elsewhere they are absent.
        "vast_container_label": os.environ.get("VAST_CONTAINERLABEL"), "vast_contract_id": os.environ.get("CONTAINER_ID"),
    }


class GpuSampler:
    """nvidia-smi (NVML) sampled every 100 ms: memory.used MiB, power W, SM clock MHz, temperature C."""
    FIELDS = "memory.used,power.draw,clocks.sm,temperature.gpu"

    def __init__(self):
        self.samples = []  # (unix_time, mem_mib, power_w, sm_mhz, temp_c)
        self.p = subprocess.Popen(["nvidia-smi", "-i", "0", f"--query-gpu={self.FIELDS}", "--format=csv,noheader,nounits", "-lms", "100"],
                                  stdout=subprocess.PIPE, text=True)
        self.t = threading.Thread(target=self._read, daemon=True)
        self.t.start()

    def _read(self):
        for line in self.p.stdout:
            try:
                v = [float(x) for x in line.strip().split(", ")]
                self.samples.append((time.time(), *v))
            except ValueError:
                pass

    def window(self, t0, t1):
        return [s for s in self.samples if t0 <= s[0] <= t1]

    def stop(self):
        self.p.terminate()
        try:
            self.p.wait(5)
        except subprocess.TimeoutExpired:
            self.p.kill()


def summarize_window(samples):
    if not samples:
        return None
    mem = [s[1] for s in samples]
    pw = [s[2] for s in samples]
    clk = [s[3] for s in samples]
    return {"n_samples": len(samples), "mem_used_peak_mib": max(mem), "mem_used_peak_gib": round(max(mem) / 1024, 3),
            "power_w_median": statistics.median(pw), "power_w_max": max(pw), "sm_clock_mhz_median": statistics.median(clk),
            "temp_c_max": max(s[4] for s in samples)}


# ---------------------------------------------------------------- downloads
def download(url, dest, sha256=None):
    if os.path.exists(dest) and (sha256 is None or sha256_file(dest) == sha256):
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    log("download", url)
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 24)
    if sha256 and sha256_file(tmp) != sha256:
        raise RuntimeError(f"sha256 mismatch for {url}")
    os.replace(tmp, dest)
    return dest


def setup_llamacpp(eng):
    """Download + unpack a pinned llama.cpp release archive (and its cudart archive if given)."""
    d = os.path.join(HOME, "engines", eng["id"])
    marker = os.path.join(d, ".ok")
    if not os.path.exists(marker):
        os.makedirs(d, exist_ok=True)
        for a in eng["archives"]:
            p = download(a["url"], os.path.join(HOME, "downloads", os.path.basename(a["url"])), a["sha256"])
            with tarfile.open(p) as tf:
                tf.extractall(d)
        open(marker, "w").close()
    server = None
    for root, _, files in os.walk(d):
        if "llama-server" in files:
            server = os.path.join(root, "llama-server")
    if not server:
        raise RuntimeError("llama-server not found in " + d)
    bindir = os.path.dirname(server)
    libdirs = sorted({root for root, _, files in os.walk(d) if any(f.endswith(".so") or ".so." in f for f in files)})
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = ":".join(libdirs + [env.get("LD_LIBRARY_PATH", "")])
    ver = subprocess.run([server, "--version"], capture_output=True, text=True, env=env)
    return bindir, env, (ver.stdout + ver.stderr).strip()


def hf_download(repo, revision, files=None, local_dir=None, allow=None):
    """Download a pinned HF revision (whole repo, or listed files) with the hf CLI / huggingface_hub."""
    local_dir = local_dir or os.path.join(HOME, "weights", repo.replace("/", "__"), revision)
    os.makedirs(local_dir, exist_ok=True)
    marker = os.path.join(local_dir, ".gmb-ok-" + hashlib.sha1(json.dumps([files or [], allow or []]).encode()).hexdigest()[:10])
    if os.path.exists(marker):
        return local_dir
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError:
        hf_hub_download = snapshot_download = None
    t0 = time.time()
    if files:
        for fn in files:
            if hf_hub_download:
                hf_hub_download(repo, fn, revision=revision, local_dir=local_dir)
            else:
                download(f"https://huggingface.co/{repo}/resolve/{revision}/{fn}", os.path.join(local_dir, fn))
    else:
        if not snapshot_download:
            raise RuntimeError("whole-repo download needs huggingface_hub (pip install huggingface_hub)")
        snapshot_download(repo, revision=revision, local_dir=local_dir, allow_patterns=allow)
    log(f"weights {repo}@{revision[:10]} ready in {time.time() - t0:.0f}s")
    open(marker, "w").close()
    return local_dir


# ---------------------------------------------------------------- HTTP client
def http_json(port, path, body=None, timeout=600):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    c.request("POST" if body is not None else "GET", path, body=json.dumps(body) if body is not None else None,
              headers={"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, (json.loads(data) if data[:1] in (b"{", b"[") else data.decode(errors="replace"))


def stream_completion(port, prompt_ids, max_tokens, extra):
    """One streamed /v1/completions request. Returns timing record with every chunk arrival time."""
    body = {"model": "bench", "prompt": prompt_ids, "max_tokens": max_tokens, "temperature": 0.0,
            "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    body.update(extra)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    t_send = time.perf_counter()
    c.request("POST", "/v1/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:500]!r}")
    chunk_t, usage, timings, text = [], None, None, []
    buf = b""
    while True:
        line = r.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        now = time.perf_counter()
        ev = json.loads(payload)
        ch = ev.get("choices") or []
        if ch and (ch[0].get("text") or ch[0].get("finish_reason") is None):
            chunk_t.append(now)
            text.append(ch[0].get("text") or "")
        if ev.get("usage"):
            usage = ev["usage"]
        if ev.get("timings"):
            timings = ev["timings"]
    t_end = time.perf_counter()
    c.close()
    n_out = usage.get("completion_tokens") if usage else len(chunk_t)
    rec = {"t_send": t_send, "t_end": t_end, "ttft_ms": (chunk_t[0] - t_send) * 1000 if chunk_t else None,
           "n_chunks": len(chunk_t), "completion_tokens": n_out, "prompt_tokens": usage.get("prompt_tokens") if usage else None,
           "decode_tok_s": ((n_out - 1) / (chunk_t[-1] - chunk_t[0])) if len(chunk_t) > 1 and chunk_t[-1] > chunk_t[0] else None,
           "e2e_s": t_end - t_send, "server_timings": timings, "text_head": "".join(text)[:80]}
    return rec


# ---------------------------------------------------------------- engines
def start_server(cfg, port, logf):
    eng = cfg["engine"]
    w = cfg["weights"]
    info = {}
    if eng["kind"] == "llama.cpp":
        bindir, env, ver = setup_llamacpp(eng)
        info["engine_version_output"] = ver
        wdir = hf_download(w["repo"], w["revision"], w["files"])
        model = os.path.join(wdir, w["files"][0])
        cmd = [os.path.join(bindir, "llama-server"), "-m", model, "--host", "127.0.0.1", "--port", str(port), "-a", "bench"] + cfg["engine_args"]
    elif eng["kind"] == "vllm":
        env = dict(os.environ)
        import importlib.metadata as md
        info["engine_version_output"] = md.version("vllm")
        info["vllm_build_commit"] = os.environ.get("VLLM_BUILD_COMMIT")
        if eng.get("pip_version") and md.version("vllm") != eng["pip_version"]:
            raise RuntimeError(f"vllm {md.version('vllm')} != pinned {eng['pip_version']}; use the pinned image")
        wdir = hf_download(w["repo"], w["revision"], w.get("files"), allow=w.get("allow"))
        cmd = ["vllm", "serve", wdir, "--served-model-name", "bench", "--host", "127.0.0.1", "--port", str(port)] + cfg["engine_args"]
    elif eng["kind"] == "sglang":
        env = dict(os.environ)
        import importlib.metadata as md
        info["engine_version_output"] = md.version("sglang")
        wdir = hf_download(w["repo"], w["revision"], w.get("files"), allow=w.get("allow"))
        cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", wdir, "--served-model-name", "bench",
               "--host", "127.0.0.1", "--port", str(port)] + cfg["engine_args"]
    else:
        raise ValueError(eng["kind"])
    info["server_cmd"] = cmd
    log("start:", " ".join(cmd))
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    deadline = t0 + 3600
    while time.time() < deadline:
        if p.poll() is not None:
            raise RuntimeError(f"server exited with {p.returncode}; see log")
        try:
            st, _ = http_json(port, "/v1/models", timeout=5)
            if st == 200:
                if eng["kind"] == "llama.cpp":
                    st2, _ = http_json(port, "/health", timeout=5)
                    if st2 != 200:
                        raise OSError
                break
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(2)
    else:
        raise RuntimeError("server not ready in 3600 s")
    info["server_ready_s"] = round(time.time() - t0, 2)
    info["server_ready_scope"] = "process start -> /v1/models answers (weights on local disk, page cache state not controlled); engine init + model load, not a cold start"
    return p, info


def stop_server(p):
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def tokenize_corpus(port, kind):
    raw = open(CORPUS, "rb").read()
    if hashlib.sha256(raw).hexdigest() != CORPUS_SHA256:
        raise RuntimeError("corpus file changed")
    text = raw.decode("utf-8")
    paras, cur = [], ""
    for para in text.split("\n\n"):
        cur += para + "\n\n"
        if len(cur) > 8000:
            paras.append(cur)
            cur = ""
    if cur:
        paras.append(cur)
    toks = []
    for chunk in paras:
        if kind == "llama.cpp":
            st, r = http_json(port, "/tokenize", {"content": chunk, "add_special": False})
        else:
            st, r = http_json(port, "/tokenize", {"model": "bench", "prompt": chunk, "add_special_tokens": False})
        if st != 200:
            raise RuntimeError(f"tokenize failed: {r}")
        toks.extend(r["tokens"])
    return toks


# ---------------------------------------------------------------- workloads
def run_b1(port, windows, extra, repeats, out_tokens):
    for i in range(WARMUP_B1):
        stream_completion(port, windows.pop(0), out_tokens, extra)
    recs = []
    t0 = time.time()
    for i in range(repeats):
        recs.append(stream_completion(port, windows.pop(0), out_tokens, extra))
        log(f"  b1 #{i}: ttft {recs[-1]['ttft_ms']:.1f} ms, decode {recs[-1]['decode_tok_s']:.2f} tok/s, out {recs[-1]['completion_tokens']}")
    return recs, t0, time.time()


def run_round(port, prompts, extra, out_tokens):
    res = [None] * len(prompts)
    errs = []
    gate = threading.Barrier(len(prompts))

    def go(i):
        try:
            gate.wait()
            res[i] = stream_completion(port, prompts[i], out_tokens, extra)
        except Exception as e:  # noqa
            errs.append(repr(e))
    th = [threading.Thread(target=go, args=(i,)) for i in range(len(prompts))]
    [t.start() for t in th]
    [t.join() for t in th]
    if errs:
        raise RuntimeError(errs[0])
    t_first = min(r["t_send"] for r in res)
    t_last = max(r["t_end"] for r in res)
    total = sum(r["completion_tokens"] for r in res)
    return {"requests": res, "wall_s": t_last - t_first, "output_tokens": total, "aggregate_output_tok_s": total / (t_last - t_first),
            "ttft_ms_median": statistics.median(r["ttft_ms"] for r in res)}


def run_cN(port, windows, extra, repeats, conc, out_tokens):
    for _ in range(WARMUP_C16_ROUNDS):
        run_round(port, [windows.pop(0) for _ in range(conc)], extra, out_tokens)
    rounds = []
    t0 = time.time()
    for i in range(repeats):
        rounds.append(run_round(port, [windows.pop(0) for _ in range(conc)], extra, out_tokens))
        log(f"  c{conc} #{i}: {rounds[-1]['aggregate_output_tok_s']:.1f} tok/s aggregate, ttft median {rounds[-1]['ttft_ms_median']:.0f} ms")
    return rounds, t0, time.time()


def run_llama_bench(cfg, result, sampler, outdir):
    """Publisher-style llama-bench run (synthetic tokens), kept separate from the server workloads."""
    try:
        bindir, env, ver = setup_llamacpp(cfg["engine"])
        result["engine"] = {"engine_version_output": ver}
        w = cfg["weights"]
        wdir = hf_download(w["repo"], w["revision"], w["files"])
        cmd = [os.path.join(bindir, "llama-bench"), "-m", os.path.join(wdir, w["files"][0]), "-o", "json"] + cfg["engine_args"]
        result["engine"]["cmd"] = cmd
        log("run:", " ".join(cmd))
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        t1 = time.time()
        open(os.path.join(outdir, "llama-bench.log"), "w").write(p.stderr)
        result["llama_bench"] = json.loads(p.stdout) if p.returncode == 0 else None
        if p.returncode != 0:
            result["error"] = p.stderr[-2000:]
        result["gpu_whole_run"] = summarize_window(sampler.window(t0, t1))
    except Exception as e:
        result["error"] = repr(e)
    finally:
        sampler.stop()
        result["finished_utc"] = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        with open(os.path.join(outdir, "result.json"), "w") as f:
            json.dump(result, f, indent=1)
        log("wrote", os.path.join(outdir, "result.json"))
        for t in (result.get("llama_bench") or []):
            log(f"  n_prompt={t.get('n_prompt')} n_gen={t.get('n_gen')} avg_ts={t.get('avg_ts')} stddev={t.get('stddev_ts')}")
    return 0 if "error" not in result else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--configs", default=os.path.join(HERE, "configs.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--prefetch", action="store_true", help="only download the engine and weights for --config, then exit")
    a = ap.parse_args()
    configs = {c["id"]: c for c in json.load(open(a.configs))["configs"]}
    if a.list or not a.config:
        for k, c in configs.items():
            print(k, "|", c["engine"]["kind"], c["weights"]["repo"], c.get("quant"))
        return
    cfg = configs[a.config]
    if a.prefetch:
        if cfg["engine"]["kind"] == "llama.cpp":
            setup_llamacpp(cfg["engine"])
        w = cfg["weights"]
        hf_download(w["repo"], w["revision"], w.get("files"), allow=w.get("allow"))
        return 0
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    outdir = os.path.join(a.out, cfg["id"], stamp + "-" + socket.gethostname())
    os.makedirs(outdir, exist_ok=True)
    result = {"schema": "gomodel-bench/llm/1", "config": cfg, "started_utc": stamp, "repeats": a.repeats,
              "harness_commit": sh("git -C " + HERE + " rev-parse HEAD") or None,
              "harness_dirty": bool(sh("git -C " + HERE + " status --porcelain -- .")),
              "host": capture_host(outdir)}
    log("host:", json.dumps(result["host"]["gpu"]))
    try:
        if cfg["engine"]["kind"] in ("vllm", "sglang"):
            with open(os.path.join(outdir, "pip-freeze.txt"), "w") as f:
                f.write(sh([sys.executable, "-m", "pip", "freeze"]))
    except Exception:
        pass
    sampler = GpuSampler()
    time.sleep(1)
    if cfg.get("mode") == "llama-bench":
        return run_llama_bench(cfg, result, sampler, outdir)
    result["gpu_idle_before"] = summarize_window(sampler.window(time.time() - 1, time.time()))
    logf = open(os.path.join(outdir, "server.log"), "w")
    p = None
    try:
        t_launch = time.time()
        p, info = start_server(cfg, a.port, logf)
        result["engine"] = info
        result["gpu_during_load"] = summarize_window(sampler.window(t_launch, time.time()))
        kind = cfg["engine"]["kind"]
        toks = tokenize_corpus(a.port, kind)
        result["corpus_tokens"] = len(toks)
        extra = dict(cfg.get("request_extra", {}))
        if kind == "llama.cpp":
            extra.setdefault("cache_prompt", False)
        result["request_body_example"] = {"model": "bench", "prompt": "<1024 token ids>", "max_tokens": 256, "temperature": 0.0,
                                          "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}, **extra}
        result["workloads"] = {}
        for wid in cfg.get("workloads", list(WORKLOADS)):
            conc, n_in, n_out = WORKLOADS[wid]
            n_windows = (WARMUP_B1 + a.repeats) if conc == 1 else (WARMUP_C16_ROUNDS + a.repeats) * conc
            # Fixed, non-overlapping 1024-token windows; same windows for every engine that shares a tokenizer.
            base = 0 if conc == 1 else (WARMUP_B1 + 10)
            windows = [toks[(base + k) * n_in:(base + k + 1) * n_in] for k in range(n_windows)]
            if len(windows[-1]) != n_in:
                raise RuntimeError("corpus too short")
            log(f"workload {wid}")
            try:
                if conc == 1:
                    recs, t0, t1 = run_b1(a.port, windows, extra, a.repeats, n_out)
                    ok = all(r["completion_tokens"] == n_out for r in recs)
                    summ = {"decode_tok_s_median": statistics.median(r["decode_tok_s"] for r in recs),
                            "ttft_ms_median": statistics.median(r["ttft_ms"] for r in recs),
                            "e2e_s_median": statistics.median(r["e2e_s"] for r in recs)}
                    raw = recs
                else:
                    rounds, t0, t1 = run_cN(a.port, windows, extra, a.repeats, conc, n_out)
                    ok = all(r["completion_tokens"] == n_out for rd in rounds for r in rd["requests"])
                    summ = {"aggregate_output_tok_s_median": statistics.median(r["aggregate_output_tok_s"] for r in rounds),
                            "ttft_ms_median_of_round_medians": statistics.median(r["ttft_ms_median"] for r in rounds)}
                    raw = rounds
                summ["gpu"] = summarize_window(sampler.window(t0, t1))
                summ["all_outputs_exact_length"] = ok
                prompt_tokens = sorted({r["prompt_tokens"] for r in (raw if conc == 1 else [x for rd in raw for x in rd["requests"]])})
                summ["prompt_tokens_reported"] = prompt_tokens
                result["workloads"][wid] = {"summary": summ, "raw": raw, "t0": t0, "t1": t1}
                log(f"  -> {json.dumps({k: v for k, v in summ.items() if k != 'gpu'})} peak {summ['gpu']['mem_used_peak_gib'] if summ['gpu'] else None} GiB")
            except Exception as e:
                result["workloads"][wid] = {"error": repr(e)}
                log(f"  workload {wid} failed: {e!r}")
                if p.poll() is not None:
                    break
        result["gpu_whole_run"] = summarize_window(sampler.window(t_launch, time.time()))
    except Exception as e:
        result["error"] = repr(e)
        log("FAILED:", repr(e))
    finally:
        if p:
            stop_server(p)
        sampler.stop()
        logf.close()
        result["finished_utc"] = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        with open(os.path.join(outdir, "result.json"), "w") as f:
            json.dump(result, f, indent=1)
        log("wrote", os.path.join(outdir, "result.json"))
    return 0 if "error" not in result else 1


if __name__ == "__main__":
    sys.exit(main())