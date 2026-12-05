"""gomodel-bench video runner for stable-diffusion.cpp (community C++/ggml runtime) through its own sd-server.

Usage:
  python run_sdcpp.py --case <name> --warmup 1 --runs 3 --out results/x.json \
      --width 1344 --height 768 --frames 124 --steps 50 [--cfg 5 --negative-file wan-negative.txt] -- <sd-server flags>

The server is started once (models stay loaded between requests, as in normal use), then one native
POST /sdcpp/v1/vid_gen job per run is submitted and polled to completion. Timing is client wall clock from
submit to the job's terminal "completed" status, which includes the server's output encoding.
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gmb_video  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def http(method, url, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    split = sys.argv.index("--")
    own, server_argv = sys.argv[1:split], sys.argv[split + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--server", default="/opt/gmb/stable-diffusion.cpp/build/bin/sd-server")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--frames", type=int, default=124)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--negative-file", default=None, help="negative prompt file under prompts/ (default: none)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(own)
    with open(os.path.join(HERE, "prompts", "t2va.txt"), encoding="utf-8") as f:
        prompt = f.read().strip()
    negative = ""
    if args.negative_file:
        with open(os.path.join(HERE, "prompts", args.negative_file), encoding="utf-8") as f:
            negative = f.read().strip()

    out_dir = os.path.dirname(os.path.abspath(args.out))
    env = gmb_video.capture_env(os.path.join(out_dir, "env-" + args.case))
    env["sdcpp_commit"] = subprocess.run(["git", "-C", os.path.dirname(os.path.dirname(os.path.dirname(args.server))),
                                          "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    log = open(os.path.splitext(args.out)[0] + ".server.log", "w")
    sampler = gmb_video.DeviceHostSampler()
    sampler.start()
    t0 = time.perf_counter()
    srv = subprocess.Popen([args.server, "--listen-ip", "127.0.0.1", "--listen-port", str(args.port), *server_argv],
                           stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{args.port}"
    caps = None
    try:
        for _ in range(1800):
            if srv.poll() is not None:
                raise SystemExit(f"sd-server exited with {srv.returncode}; see server log")
            try:
                caps = http("GET", base + "/sdcpp/v1/capabilities")
                break
            except Exception:  # noqa: BLE001
                time.sleep(1)
        start_s = time.perf_counter() - t0
        start_peaks = sampler.stop()
        print(json.dumps({"server_ready_s": round(start_s, 2), **start_peaks}), flush=True)

        body = {"prompt": prompt, "negative_prompt": negative, "width": args.width, "height": args.height,
                "seed": args.seed, "video_frames": args.frames, "fps": args.fps,
                "sample_params": {"sample_steps": args.steps, "guidance": {"txt_cfg": args.cfg}},
                "output_format": "avi"}
        keep = {}

        def generate(i):
            job = http("POST", base + "/sdcpp/v1/vid_gen", body)
            while True:
                st = http("GET", base + job["poll_url"])
                if st["status"] in ("completed", "failed", "cancelled"):
                    break
                time.sleep(0.2)
            if st["status"] != "completed":
                raise SystemExit(f"job {st['status']}: {json.dumps(st)[:2000]}")
            keep["last"] = st
            res = st.get("result") or {}
            return {"server_elapsed_s": (st["completed"] - st["started"]) / 1000.0 if st.get("started") else None,
                    "result_keys": sorted(res.keys())}

        runs = gmb_video.timed_loop(generate, sampler, args.warmup, args.runs, cuda_sync=False)
        res = keep["last"].get("result") or {}
        for k, v in res.items():
            if k == "b64_json" and isinstance(v, str):  # sd-server returns the encoded video as a top-level string
                with open(os.path.splitext(args.out)[0] + "." + res.get("output_format", "avi"), "wb") as f:
                    f.write(base64.b64decode(v))
            elif isinstance(v, list) and v and isinstance(v[0], dict) and "b64_json" in v[0]:
                with open(os.path.splitext(args.out)[0] + ".avi", "wb") as f:
                    f.write(base64.b64decode(v[0]["b64_json"]))
            elif isinstance(v, dict) and "data" in v:
                with open(os.path.splitext(args.out)[0] + ".avi", "wb") as f:
                    f.write(base64.b64decode(v["data"]))
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=60)
        except subprocess.TimeoutExpired:
            srv.kill()

    payload = {
        "case": args.case,
        "harness": "gomodel-bench/video/run_sdcpp.py",
        "harness_commit": os.environ.get("GMB_HARNESS_COMMIT"),
        "engine": {"name": "stable-diffusion.cpp sd-server", "revision": env.get("sdcpp_commit")},
        "server_argv": server_argv,
        "request": {k: v for k, v in body.items() if k != "prompt"},
        "workload": {"width": args.width, "height": args.height, "num_frames": args.frames, "fps": args.fps,
                     "steps": args.steps, "cfg": args.cfg, "seed": args.seed,
                     "negative_prompt_file": args.negative_file},
        "server_ready_s": round(start_s, 2),
        "runs": runs,
        "summary": gmb_video.summarize(runs),
        "capabilities": caps,
        "env": env,
        "timing_scope": "client wall clock from POST /sdcpp/v1/vid_gen to terminal 'completed' (includes server-side AVI encoding)",
        "vram_basis": "NVML device memory used (whole GPU), sampled every 50 ms during each run",
        "host_ram_basis": "RSS of the benchmark process tree incl. sd-server (mmapped weight pages count once resident), sampled every 50 ms",
    }
    gmb_video.write_result(args.out, payload)
    print(json.dumps(payload["summary"]), flush=True)


if __name__ == "__main__":
    main()