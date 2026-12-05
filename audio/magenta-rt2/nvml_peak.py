#!/usr/bin/env python3
"""Run a command and sample NVML device memory `used` (GPU 0, all processes) every 10 ms until it exits.

  python nvml_peak.py --out vram.json -- <command ...>
"""
import argparse
import json
import subprocess
import sys
import threading
import time

import pynvml

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--interval-ms", type=float, default=10)
ap.add_argument("cmd", nargs=argparse.REMAINDER)
a = ap.parse_args()
cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(0)
base = pynvml.nvmlDeviceGetMemoryInfo(h).used
peak = [base, 0]
stop = threading.Event()


def loop():
    while not stop.is_set():
        u = pynvml.nvmlDeviceGetMemoryInfo(h).used
        if u > peak[0]:
            peak[0] = u
        peak[1] += 1
        time.sleep(a.interval_ms / 1000)


t = threading.Thread(target=loop, daemon=True); t.start()
t0 = time.time()
rc = subprocess.call(cmd)
stop.set(); t.join()
res = {"cmd": cmd, "returncode": rc, "wall_s": time.time() - t0, "baseline_used_bytes": base,
       "peak_used_bytes": peak[0], "peak_used_mib": peak[0] / 2**20, "peak_used_gib": peak[0] / 2**30,
       "samples": peak[1], "interval_ms": a.interval_ms,
       "power_limit_w": pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000,
       "driver": pynvml.nvmlSystemGetDriverVersion()}
open(a.out, "w").write(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("returncode", "peak_used_mib", "wall_s")}))
sys.exit(rc)