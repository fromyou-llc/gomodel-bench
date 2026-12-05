#!/usr/bin/env python3
"""Time Kandinsky ImageSR 2.0 upscaling on one GPU: official BF16 eager or stella-imagesr2 (original / fast).

One process = one engine + one workload. Warm-up runs are not timed. Each timed run is wall time from
an RGB uint8 array in host memory to the finished upscaled RGB uint8 array in host memory.
Device memory is sampled with NVML every 5 ms over the warm-up and timed runs (device `used`, all processes).

  python bench_sr2.py --engine official --workload 2k-square --out results/official_2k-square.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from inputs import WORKLOADS, make_input  # noqa: E402


class NvmlSampler:
    def __init__(self, interval_s: float = 0.005):
        import pynvml
        self.nv = pynvml
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.interval_s = interval_s
        self.peak_used = 0
        self.samples = 0
        self.power_mw = []
        self._stop = threading.Event()
        self._t = None

    def used(self) -> int:
        return int(self.nv.nvmlDeviceGetMemoryInfo(self.h).used)

    def _run(self):
        n = 0
        while not self._stop.is_set():
            u = self.used()
            if u > self.peak_used:
                self.peak_used = u
            if n % 20 == 0:
                try:
                    self.power_mw.append(self.nv.nvmlDeviceGetPowerUsage(self.h))
                except Exception:
                    pass
            n += 1
            self.samples += 1
            time.sleep(self.interval_s)

    def start(self):
        self.peak_used = self.used()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def stop(self):
        self._stop.set()
        self._t.join()

    def gpu_info(self) -> dict:
        nv, h = self.nv, self.h
        def q(f, *a):
            try:
                return f(h, *a)
            except Exception:
                return None
        name = q(nv.nvmlDeviceGetName)
        return {
            "name": name.decode() if isinstance(name, bytes) else name,
            "driver": nv.nvmlSystemGetDriverVersion() if True else None,
            "power_limit_w": (q(nv.nvmlDeviceGetPowerManagementLimit) or 0) / 1000,
            "enforced_power_limit_w": (q(nv.nvmlDeviceGetEnforcedPowerLimit) or 0) / 1000,
            "max_power_limit_w": ((q(nv.nvmlDeviceGetPowerManagementLimitConstraints) or (0, 0))[1]) / 1000,
            "memory_total_bytes": int(nv.nvmlDeviceGetMemoryInfo(h).total),
            "pcie_gen": q(nv.nvmlDeviceGetCurrPcieLinkGeneration),
            "pcie_width": q(nv.nvmlDeviceGetCurrPcieLinkWidth),
        }


def load_engine(name: str, args):
    if name == "official":
        import torch
        from kandinsky_image_sr import KandinskyImageSRPipeline
        pipe = KandinskyImageSRPipeline.from_pretrained(
            args.official_model, revision=args.official_revision, dtype=torch.bfloat16
        ).to("cuda")
        from PIL import Image

        def run(arr: np.ndarray, scale: int) -> np.ndarray:
            out = pipe(Image.fromarray(arr), upscale_factor=scale, creativity=0).images[0]
            return np.asarray(out.convert("RGB"))

        return run, {"torch": torch.__version__, "cuda": torch.version.cuda}
    preset = {"stella-original": "original", "stella-fast": "fast"}[name]
    os.environ.setdefault("STELLA_SR2_LIB", str(Path(args.stella_repo) / "build" / "libupscale_sm120.so"))
    sys.path.insert(0, str(args.stella_repo))
    from python.stella_imagesr2 import ImageSR2Engine
    plan = Path(args.weights) / "caches" / ("plans_sm120_fast.txt" if preset == "fast" else "plans_sm120_lossless.txt")
    # the shipped exact plan pins are RTX 5090 (sm_120) cuDNN/cuBLASLt choices; other GPUs use the engine's heuristics
    import pynvml
    pynvml.nvmlInit()
    cc_major = pynvml.nvmlDeviceGetCudaComputeCapability(pynvml.nvmlDeviceGetHandleByIndex(0))[0]
    use_plan = bool(args.plan_cache) and plan.exists() and cc_major == 12
    eng = ImageSR2Engine(preset=preset, weights_dir=args.weights, plan_cache_path=str(plan) if use_plan else "")

    def run(arr: np.ndarray, scale: int) -> np.ndarray:
        out, _gpu_ms = eng.upscale_rgb(arr, scale=scale, creativity=0)
        return out

    return run, {"boot": eng.boot_info(), "plan_cache": str(plan) if use_plan else None, "cc_major": cc_major}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=["official", "stella-original", "stella-fast"])
    ap.add_argument("--workload", required=True, choices=sorted(WORKLOADS))
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-output", default=None, help="write the first timed output as .npy")
    ap.add_argument("--official-model", default="kandinskylab/Kandinsky-ImageSR-2.0")
    ap.add_argument("--official-revision", default="124c46dec91d01085e2f13cb791bb8ca04ff5722")
    ap.add_argument("--stella-repo", default=str(HERE / "stella-imagesr2"))
    ap.add_argument("--weights", default=str(HERE / "weights"))
    ap.add_argument("--plan-cache", type=int, default=1)
    args = ap.parse_args()

    wl = WORKLOADS[args.workload]
    arr = make_input(wl["input"])
    sampler = NvmlSampler()
    t0 = time.perf_counter()
    run, engine_info = load_engine(args.engine, args)
    init_s = time.perf_counter() - t0

    sampler.start()
    warm, timed = [], []
    first_out = None
    for _ in range(args.warmup):
        t = time.perf_counter(); out = run(arr, wl["scale"]); warm.append(time.perf_counter() - t)
    for i in range(args.runs):
        t = time.perf_counter(); out = run(arr, wl["scale"]); timed.append(time.perf_counter() - t)
        if i == 0:
            first_out = out
    sampler.stop()

    exp = (wl["out_h"], wl["out_w"], 3)
    if tuple(first_out.shape) != exp:
        raise SystemExit(f"unexpected output shape {first_out.shape}, expected {exp}")
    if args.save_output:
        np.save(args.save_output, first_out)
    res = {
        "engine": args.engine, "workload": args.workload, "workload_def": wl,
        "warmup_s": warm, "timed_s": timed, "median_s": statistics.median(timed),
        "vram_peak_bytes": sampler.peak_used, "vram_peak_gib": sampler.peak_used / 2**30,
        "vram_peak_mib": sampler.peak_used / 2**20, "nvml_samples": sampler.samples,
        "power_w_samples": [p / 1000 for p in sampler.power_mw],
        "process_init_s": init_s, "engine_info": engine_info, "gpu": sampler.gpu_info(),
        "output_shape": list(first_out.shape), "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("engine", "workload", "median_s", "vram_peak_gib", "process_init_s")}))


if __name__ == "__main__":
    main()