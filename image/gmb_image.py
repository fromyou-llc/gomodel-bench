"""Shared pieces for the gomodel-bench image runners: NVML device-memory sampler, host RAM sampler,
prompt set, host capture and result writing. Every number in a result file comes from a raw sample kept in it."""
import json, os, platform, statistics, subprocess, sys, threading, time

import psutil
import pynvml

HERE = os.path.dirname(os.path.abspath(__file__))
GiB = 2 ** 30


def load_prompts():
    with open(os.path.join(HERE, "prompts.json")) as f:
        return json.load(f)


class Sampler:
    """Samples NVML device memory `used` (GPU 0, all processes) and host RAM every `interval_ms`.
    Host RAM: RSS of the given process tree (pids) and system-wide used memory."""

    def __init__(self, pids=None, interval_ms=10):
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.pids = pids or [os.getpid()]
        self.interval = interval_ms / 1000
        self.reset()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def reset(self):
        self.dev_peak = 0
        self.rss_peak = 0
        self.sys_used_peak = 0
        self.n = 0

    def _rss(self):
        tot = 0
        for pid in self.pids:
            try:
                p = psutil.Process(pid)
                procs = [p] + p.children(recursive=True)
            except psutil.Error:
                continue
            for q in procs:
                try:
                    tot += q.memory_info().rss
                except psutil.Error:
                    pass
        return tot

    def _loop(self):
        k = 0
        while not self._stop.is_set():
            u = pynvml.nvmlDeviceGetMemoryInfo(self.h).used
            if u > self.dev_peak:
                self.dev_peak = u
            if k % 5 == 0:  # host RAM every 5th sample (50 ms at 10 ms)
                r = self._rss()
                if r > self.rss_peak:
                    self.rss_peak = r
                vm = psutil.virtual_memory()
                su = vm.total - vm.available
                if su > self.sys_used_peak:
                    self.sys_used_peak = su
            self.n += 1
            k += 1
            time.sleep(self.interval)

    def snapshot(self):
        return {"device_used_peak_bytes": self.dev_peak, "device_used_peak_gib": self.dev_peak / GiB,
                "process_tree_rss_peak_bytes": self.rss_peak, "process_tree_rss_peak_gib": self.rss_peak / GiB,
                "system_used_peak_gib": self.sys_used_peak / GiB, "samples": self.n}

    def stop(self):
        self._stop.set()
        self._t.join()


def gpu_info():
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    q = lambda f, *a: (lambda: f(h, *a))
    def safe(fn):
        try:
            return fn()
        except Exception as e:  # noqa
            return None
    return {
        "name": pynvml.nvmlDeviceGetName(h),
        "driver": pynvml.nvmlSystemGetDriverVersion(),
        "cuda_driver_version": safe(lambda: pynvml.nvmlSystemGetCudaDriverVersion_v2()),
        "power_limit_w": safe(lambda: pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000),
        "power_max_w": safe(lambda: pynvml.nvmlDeviceGetPowerManagementLimitConstraints(h)[1] / 1000),
        "memory_total_bytes": pynvml.nvmlDeviceGetMemoryInfo(h).total,
        "pcie_gen": safe(lambda: pynvml.nvmlDeviceGetCurrPcieLinkGeneration(h)),
        "pcie_gen_max": safe(lambda: pynvml.nvmlDeviceGetMaxPcieLinkGeneration(h)),
        "pcie_width": safe(lambda: pynvml.nvmlDeviceGetCurrPcieLinkWidth(h)),
        "pcie_width_max": safe(lambda: pynvml.nvmlDeviceGetMaxPcieLinkWidth(h)),
        "uuid": safe(lambda: pynvml.nvmlDeviceGetUUID(h)),
    }


def host_info():
    cpu = None
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"cpu": cpu, "cpu_count": os.cpu_count(), "ram_total_gib": psutil.virtual_memory().total / GiB,
            "kernel": platform.release(), "python": sys.version.split()[0],
            "vast_machine_id": os.environ.get("GMB_MACHINE_ID"), "host_label": os.environ.get("GMB_HOST_LABEL")}


def harness_commit():
    try:
        return subprocess.check_output(["git", "-C", HERE, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def summarize(samples_s):
    return {"median_s": statistics.median(samples_s), "mean_s": statistics.fmean(samples_s),
            "min_s": min(samples_s), "max_s": max(samples_s), "n": len(samples_s)}


def write_result(path, res):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res.get(k) for k in ("model", "engine", "workload_id")} | res.get("summary", {}) |
                     {"vram_peak_gib": res.get("memory", {}).get("device_used_peak_gib"),
                      "host_rss_peak_gib": res.get("memory", {}).get("process_tree_rss_peak_gib")}))