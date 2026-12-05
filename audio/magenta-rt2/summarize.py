#!/usr/bin/env python3
"""Mean RTF over the four 30 s requests (warm-up excluded) and NVML device peak, per engine."""
import csv
import json
import sys
from pathlib import Path

res = Path(sys.argv[1]); out = []
for name in ("audiocpp-f16", "audiocpp-q8_0", "official"):
    m = res / name / "metrics.csv"
    if not m.exists():
        continue
    rows = [r for r in csv.DictReader(m.open()) if r["case"] != "warmup"]
    rtf = [float(r["rtf"]) for r in rows]
    vram = json.loads((res / f"{name}_vram.json").read_text())
    rec = {"engine": name, "rtf_mean": sum(rtf) / len(rtf), "rtf": rtf, "cases": [r["case"] for r in rows],
           "audio_sec": [float(r["audio_sec"]) for r in rows], "wall_ms": [float(r["wall_ms"]) for r in rows],
           "vram_peak_mib": vram["peak_used_mib"], "vram_peak_gib": vram["peak_used_gib"],
           "power_limit_w": vram["power_limit_w"], "driver": vram["driver"]}
    out.append(rec)
    print(f"{name:14s} RTF {rec['rtf_mean']:.4f}  ({', '.join(f'{x:.4f}' for x in rtf)})  peak {rec['vram_peak_mib']:.0f} MiB  @{rec['power_limit_w']:.0f} W")
(res / "summary.json").write_text(json.dumps(out, indent=1))