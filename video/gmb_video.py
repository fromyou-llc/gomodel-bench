"""Shared measurement helpers for the gomodel-bench video runners.

- DeviceHostSampler: samples NVML device memory used (whole GPU, MiB), board power, and the
  resident set size of this process tree (host RAM, includes pinned host buffers) every 50 ms.
- capture_env(): GPU / host / software facts written next to every result.
- summarize(): warm median of timed runs, peaks over timed runs.
"""
import json
import os
import platform
import statistics
import subprocess
import threading
import time

import psutil
import pynvml

MIB = 1024 * 1024


class DeviceHostSampler:
    def __init__(self, gpu_index=0, interval_s=0.05):
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        self.interval_s = interval_s
        self.proc = psutil.Process(os.getpid())
        self._stop = threading.Event()
        self._thread = None
        self.reset()

    def reset(self):
        self.vram_used_peak_mib = 0.0
        self.host_rss_peak_mib = 0.0
        self.power_peak_w = 0.0
        self.samples = 0

    def _tree_rss(self):
        total = 0
        try:
            procs = [self.proc] + self.proc.children(recursive=True)
        except psutil.Error:
            procs = [self.proc]
        for p in procs:
            try:
                total += p.memory_info().rss
            except psutil.Error:
                pass
        return total / MIB

    def sample_once(self):
        mem = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
        self.vram_used_peak_mib = max(self.vram_used_peak_mib, mem.used / MIB)
        self.host_rss_peak_mib = max(self.host_rss_peak_mib, self._tree_rss())
        try:
            self.power_peak_w = max(self.power_peak_w, pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0)
        except pynvml.NVMLError:
            pass
        self.samples += 1

    def _loop(self):
        while not self._stop.is_set():
            self.sample_once()
            time.sleep(self.interval_s)

    def start(self):
        self.reset()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()
        self.sample_once()
        return {
            "vram_used_peak_mib": round(self.vram_used_peak_mib, 1),
            "host_rss_peak_mib": round(self.host_rss_peak_mib, 1),
            "power_peak_w": round(self.power_peak_w, 1),
            "samples": self.samples,
        }


def _run(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"error: {exc}"


def _harness_hashes():
    import hashlib
    here = os.path.dirname(os.path.abspath(__file__))
    out = {}
    for name in sorted(os.listdir(here)):
        if name.endswith((".py", ".sh", ".txt")) or name == "prompts":
            p = os.path.join(here, name)
            paths = [os.path.join(p, n) for n in sorted(os.listdir(p))] if os.path.isdir(p) else [p]
            for q in paths:
                with open(q, "rb") as f:
                    out[os.path.relpath(q, here)] = hashlib.sha256(f.read()).hexdigest()[:16]
    return out


def capture_env(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "nvidia-smi-q.txt"), "w") as f:
        f.write(_run("nvidia-smi -q"))
    with open(os.path.join(out_dir, "pip-freeze.txt"), "w") as f:
        f.write(_run("python -m pip freeze 2>/dev/null || uv pip freeze"))
    gpu = _run(
        "nvidia-smi --query-gpu=name,memory.total,power.limit,power.max_limit,enforced.power.limit,"
        "power.default_limit,driver_version,pcie.link.gen.max,pcie.link.width.max,pcie.link.gen.current,"
        "pcie.link.width.current,vbios_version,serial --format=csv,noheader"
    )
    keys = ["name", "memory_total", "power_limit", "power_max_limit", "enforced_power_limit", "power_default_limit",
            "driver", "pcie_gen_max", "pcie_width_max", "pcie_gen_current", "pcie_width_current", "vbios", "serial"]
    gpu_d = dict(zip(keys, [x.strip() for x in gpu.split(",")]))
    gpu_d.pop("serial", None)
    cuda = _run("nvidia-smi | grep -o 'CUDA Version: [0-9.]*'")
    cpu = _run("lscpu | grep 'Model name' | head -1 | cut -d: -f2").strip()
    env = {
        "gpu": gpu_d,
        "cuda_driver_api": cuda,
        "cpu": cpu,
        "cpu_threads": os.cpu_count(),
        "host_ram_total_gib": round(psutil.virtual_memory().total / 2**30, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "vast_machine_id": os.environ.get("GMB_MACHINE_ID"),
        "host_country": os.environ.get("GMB_HOST_COUNTRY"),
        "harness_sha256": _harness_hashes(),
    }
    try:
        import torch
        env["torch"] = torch.__version__
        env["torch_cuda"] = torch.version.cuda
    except Exception:  # noqa: BLE001
        pass
    return env


def summarize(runs):
    timed = [r for r in runs if not r["warmup"]]
    secs = [r["seconds"] for r in timed]
    return {
        "timed_runs": len(timed),
        "median_s": statistics.median(secs) if secs else None,
        "min_s": min(secs) if secs else None,
        "max_s": max(secs) if secs else None,
        "vram_used_peak_mib": max(r["vram_used_peak_mib"] for r in timed) if timed else None,
        "vram_used_peak_gib": round(max(r["vram_used_peak_mib"] for r in timed) / 1024, 3) if timed else None,
        "host_rss_peak_gib": round(max(r["host_rss_peak_mib"] for r in timed) / 1024, 3) if timed else None,
        "power_peak_w": max(r["power_peak_w"] for r in timed) if timed else None,
    }


def timed_loop(generate, sampler, warmup, runs, log=print, cuda_sync=True):
    """generate(i) must block until the output is ready. Returns per-run records."""
    if cuda_sync:
        import torch
        sync = torch.cuda.synchronize
    else:
        def sync():
            return None
    records = []
    for i in range(warmup + runs):
        sync()
        sampler.start()
        t0 = time.perf_counter()
        info = generate(i) or {}
        sync()
        dt = time.perf_counter() - t0
        peaks = sampler.stop()
        rec = {"index": i, "warmup": i < warmup, "seconds": round(dt, 3), **peaks, **info}
        records.append(rec)
        log(json.dumps(rec), flush=True)
    return records


def write_result(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")