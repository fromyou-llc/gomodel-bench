#!/usr/bin/env python3
"""gomodel-bench audio runner: TTS, STT, music and voice-isolation timings on one GPU.

Run inside the model's own virtualenv (made by setup.sh):
    /opt/gmb/venvs/<key>/bin/python audio/gmb_audio.py --model <key>
Writes audio/results/<key>/<utc-stamp>-<host>/result.json plus every output (wav / transcript).
"""
import argparse, importlib, json, os, platform, socket, statistics, subprocess, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
import logging, warnings
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
logging.getLogger("kernels").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")
sys.path.insert(0, str(HERE))


class VramSampler:
    """Device memory.used sampled every 100 ms by nvidia-smi (NVML); GiB = 2^30 bytes."""
    def __init__(self, gpu=0):
        self.samples = []  # (t_monotonic, MiB)
        self.p = subprocess.Popen(["nvidia-smi", f"--id={gpu}", "--query-gpu=memory.used,power.draw",
                                   "--format=csv,noheader,nounits", "-lms", "100"],
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        self.t = threading.Thread(target=self._read, daemon=True); self.t.start()
    def _read(self):
        for line in self.p.stdout:
            try:
                mem, pw = [x.strip() for x in line.split(",")]
                self.samples.append((time.monotonic(), float(mem), float(pw) if pw not in ("[N/A]", "") else None))
            except ValueError:
                pass
    def peak_mib(self, t0, t1):
        v = [m for t, m, _ in self.samples if t0 <= t <= t1]
        return max(v) if v else None
    def stop(self):
        self.p.terminate()


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120).stdout
    except Exception as e:  # noqa
        return f"error: {e}"


def host_info(outdir):
    (outdir / "nvidia-smi-q.txt").write_text(sh("nvidia-smi -q"))
    (outdir / "lscpu.txt").write_text(sh("lscpu"))
    (outdir / "pip-freeze.txt").write_text(sh(f"{sys.executable} -m pip freeze 2>/dev/null || uv pip freeze --python {sys.executable}"))
    q = sh("nvidia-smi --query-gpu=name,power.limit,power.max_limit,enforced.power.limit,driver_version,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,memory.total --format=csv,noheader").strip().split(", ")
    keys = ["gpu", "power_limit_w", "power_max_limit_w", "enforced_power_limit_w", "driver", "pcie_gen_current", "pcie_gen_max", "pcie_width", "memory_total"]
    info = dict(zip(keys, q))
    cuda = [l for l in sh("nvidia-smi").splitlines() if "CUDA Version" in l]
    info["cuda_driver_api"] = cuda[0].split("CUDA Version:")[1].split()[0] if cuda else None
    info["cpu"] = next((l.split(":", 1)[1].strip() for l in sh("lscpu").splitlines() if l.startswith("Model name")), None)
    info["hostname"] = socket.gethostname()
    info["python"] = platform.python_version()
    info["vast_machine_id"] = os.environ.get("GMB_MACHINE_ID")  # set by the operator; Vast does not expose it inside the box
    try:
        import torch
        info["torch"] = torch.__version__; info["torch_cuda"] = torch.version.cuda
    except Exception:
        pass
    return info


def hf_cache_refs():
    """Every repo in the Hugging Face cache with the commit each ref points at (what an offline run loads)."""
    import glob
    root = os.environ.get("HF_HUB_CACHE") or os.path.expanduser("~/.cache/huggingface/hub")
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "*--*"))):
        refs = {Path(r).name: Path(r).read_text().strip() for r in glob.glob(os.path.join(d, "refs", "*")) if os.path.isfile(r)}
        out[Path(d).name] = {"refs": refs, "snapshots": sorted(Path(s).name for s in glob.glob(os.path.join(d, "snapshots", "*")))}
    return out


def median(x):
    return statistics.median(x) if x else None


def pct(x, p):
    if not x: return None
    s = sorted(x); k = (len(s) - 1) * p / 100; f = int(k); c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--quick", action="store_true", help="smoke test: 2 items, 1 repeat (not a result)")
    a = ap.parse_args()
    cfg = json.loads((HERE / "configs.json").read_text())[a.model]
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    outdir = Path(a.out) / a.model / f"{stamp}-{socket.gethostname()}"
    (outdir / "outputs").mkdir(parents=True, exist_ok=True)
    res = {"config_key": a.model, "config": cfg, "started_utc": stamp, "quick": a.quick, "host": host_info(outdir)}
    wl = importlib.import_module(f"workloads.{cfg['workload_kind']}")
    adapter_mod = importlib.import_module(f"adapters.{cfg['adapter']}")
    sampler = VramSampler()
    try:
        t0 = time.monotonic()
        ad = adapter_mod.Adapter(cfg, outdir)
        ad.load()
        res["model_load_s"] = round(time.monotonic() - t0, 3)
        res["model_load_basis"] = cfg.get("load_basis", "adapter load: weights already in the local Hugging Face cache, process already running; engine init + weights to GPU (+ compile/warm caches where the engine does it at load). Not a cold start.")
        res["vram_after_load_mib"] = sampler.samples[-1][1] if sampler.samples else None
        res.update(wl.run(ad, cfg, outdir, sampler, quick=a.quick, repeats=a.repeats))
    finally:
        try:
            ad.close()
        except Exception:
            pass
        sampler.stop()
    res["hf_cache"] = hf_cache_refs()
    res["hf_offline"] = os.environ.get("HF_HUB_OFFLINE") == "1"
    res["finished_utc"] = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    (outdir / "result.json").write_text(json.dumps(res, indent=2))
    summary = {k: res.get(k) for k in ("config_key", "speed", "ttfa_ms_median", "vram_peak_gib", "model_load_s", "quality")}
    print(json.dumps(summary, indent=2))
    print("RESULT_DIR", outdir)


if __name__ == "__main__":
    main()