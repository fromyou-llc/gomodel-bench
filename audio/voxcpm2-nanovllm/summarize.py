#!/usr/bin/env python3
"""Median over the three runs of RTF_per_req_mean (mean over 5 iterations of (wall - TTFB) / audio seconds) and TTFB p50."""
import json
import statistics
import sys
from pathlib import Path

res = Path(sys.argv[1]); runs = []
for f in sorted(res.glob("c1_run[0-9].json")):
    s = json.loads(f.read_text())["summary"]
    v = json.loads(f.with_name(f.stem + "_vram.json").read_text())
    ttfb = next((s[k] for k in ("ttfb_p50_s_mean", "ttfb_p50_mean") if k in s), None)
    runs.append({"run": f.stem, "rtf_per_req_mean": s.get("rtf_per_req_mean_mean"), "rtf_stdev": s.get("rtf_per_req_mean_stdev"),
                 "ttfb_p50_s": ttfb, "audio_s_per_req": s.get("audio_s_per_req_mean_mean"),
                 "vram_peak_gib": v["peak_used_gib"], "power_limit_w": v["power_limit_w"], "driver": v["driver"]})
out = {"runs": runs, "rtf_median": statistics.median(r["rtf_per_req_mean"] for r in runs),
       "ttfb_p50_median_s": statistics.median(r["ttfb_p50_s"] for r in runs if r["ttfb_p50_s"] is not None),
       "vram_peak_gib_max": max(r["vram_peak_gib"] for r in runs)}
(res / "summary.json").write_text(json.dumps(out, indent=1))
for r in runs:
    print(f"{r['run']}: RTF {r['rtf_per_req_mean']:.4f} ± {r['rtf_stdev']:.4f}  TTFB p50 {r['ttfb_p50_s']}  peak {r['vram_peak_gib']:.2f} GiB  @{r['power_limit_w']:.0f} W")
print(f"median RTF {out['rtf_median']:.4f}  TTFB p50 {out['ttfb_p50_median_s']}")