#!/usr/bin/env python3
"""GPU vetting: sustained BF16 GEMM throughput and clocks, so slow or clock-locked hosts are caught before timing.
usage: python vet_gpu.py [--seconds 20] [--out vet.json]"""
import argparse, json, threading, time, statistics
import torch, pynvml

ap = argparse.ArgumentParser()
ap.add_argument("--seconds", type=float, default=20)
ap.add_argument("--out")
a = ap.parse_args()
pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(0)
M, N, K = 4608, 3840, 20480
x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
w = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
for _ in range(20):
    x @ w
torch.cuda.synchronize()
clk, pw, stop = [], [], False

def sample():
    while not stop:
        clk.append(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM))
        pw.append(pynvml.nvmlDeviceGetPowerUsage(h) / 1000)
        time.sleep(0.05)

t = threading.Thread(target=sample); t.start()
n, t0 = 0, time.perf_counter()
while time.perf_counter() - t0 < a.seconds:
    for _ in range(50):
        x @ w
    torch.cuda.synchronize(); n += 50
dt = time.perf_counter() - t0
stop = True; t.join()
r = {"gemm": f"{M}x{N}x{K} bf16", "tflops": round(2 * M * N * K * n / dt / 1e12, 1),
     "sm_clock_mhz_median": statistics.median(clk), "power_w_median": round(statistics.median(pw), 1),
     "power_limit_w": pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000,
     "clock_event_reasons": hex(pynvml.nvmlDeviceGetCurrentClocksEventReasons(h)),
     "temperature_c": pynvml.nvmlDeviceGetTemperature(h, 0), "seconds": round(dt, 1)}
print(json.dumps(r))
if a.out:
    json.dump(r, open(a.out, "w"), indent=2)