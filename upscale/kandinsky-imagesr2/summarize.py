#!/usr/bin/env python3
"""Print one line per engine x workload: median warm seconds, NVML device peak, and PSNR vs the official BF16 output
on the same input (only when both outputs were saved by run_all.sh)."""
import json
import sys
from pathlib import Path

import numpy as np

res_dir = Path(sys.argv[1]); out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else None


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


rows = []
for f in sorted(res_dir.glob("*_*.json")):
    r = json.loads(f.read_text())
    q = None
    if out_dir and r["engine"] != "official":
        a, b = out_dir / f"{r['engine']}_{r['workload']}.npy", out_dir / f"official_{r['workload']}.npy"
        if a.exists() and b.exists():
            q = psnr(np.load(a), np.load(b))
    rows.append({"engine": r["engine"], "workload": r["workload"], "median_s": r["median_s"],
                 "timed_s": r["timed_s"], "vram_peak_gib": r["vram_peak_gib"], "psnr_vs_official_db": q,
                 "power_limit_w": r["gpu"]["enforced_power_limit_w"], "driver": r["gpu"]["driver"]})
    print(f"{r['engine']:16s} {r['workload']:12s} median {r['median_s']:8.3f} s  peak {r['vram_peak_gib']:6.2f} GiB"
          + (f"  PSNR {q:6.2f} dB" if q is not None else "") + f"  @{r['gpu']['enforced_power_limit_w']:.0f} W")
(res_dir / "summary.json").write_text(json.dumps(rows, indent=1))