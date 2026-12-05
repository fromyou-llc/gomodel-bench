"""gomodel-bench video runner for LTX-2.5 with the official ltx-pipelines DistilledPipeline (LTX-2 repo).

Usage (from the LTX-2 checkout's venv):
  python run_ltx.py --warmup 1 --runs 3 --out results/ltx.json -- <the exact ltx_pipelines.distilled CLI flags>

Everything after `--` is parsed by ltx_pipelines.distilled's own argument parser and the pipeline is constructed
exactly as its main() does; the clip is then generated warm-up + timed times in one process.
Timing: stream_chunks() until every chunk is denoised and decoded (video + audio); MP4 encode excluded.
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gmb_video  # noqa: E402


def main():
    if "--" not in sys.argv:
        sys.exit("pass the ltx_pipelines.distilled flags after --")
    split = sys.argv.index("--")
    own, ltx_argv = sys.argv[1:split], sys.argv[split + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(own)

    sys.argv = ["ltx_pipelines.distilled", *ltx_argv]
    import ltx_pipelines.distilled as D

    params = D.resolve_cli_params(distilled=True)
    parser = D.add_chunk_layout_args(
        D.add_keyframe_decode_arg(
            D.add_generated_keyframes_arg(D.default_2_stage_distilled_arg_parser(params=params, supports_auto_duration=True))
        )
    )
    a = parser.parse_args(ltx_argv)
    hdr = D.resolve_hdr_color_space(images=a.images, hdr=a.hdr)

    out_dir = os.path.dirname(os.path.abspath(args.out))
    env = gmb_video.capture_env(os.path.join(out_dir, "env-" + args.case))
    sampler = gmb_video.DeviceHostSampler()
    sampler.start()
    t0 = time.perf_counter()
    with torch.inference_mode():
        pipeline = D.DistilledPipeline(
            model_paths=a.model_paths,
            spatial_upsampler_path=a.spatial_upsampler_path,
            loras=tuple(a.lora) if a.lora else (),
            quantization=a.quantization,
            compilation_config=a.compile,
            offload_mode=a.offload_mode,
            prompt_enhancer_gemma_root=a.prompt_enhancer_gemma_root,
            diffvae_optimization=a.diffvae_optimization,
        )
    torch.cuda.synchronize()
    build_s = time.perf_counter() - t0
    build_peaks = sampler.stop()
    print(json.dumps({"build_s": round(build_s, 2), **build_peaks}), flush=True)
    vae_dtype = D.vae_dtype_for_hdr(hdr, torch.bfloat16)
    chunk_config = D.chunk_config_from_args(a)
    keep = {}

    def generate(i):
        with torch.inference_mode():
            chunks, num_frames, _ = pipeline.stream_chunks(
                prompt=a.prompt, seed=a.seed, height=a.height, width=a.width, num_frames=a.num_frames,
                frame_rate=a.frame_rate, images=a.images, vae_dtype=vae_dtype, color_space=hdr,
                enhance_prompt=a.enhance_prompt, enhance_static_cache=a.enhance_static_cache,
                tiling_config=D.AUTO_TILING, generated_keyframes=a.num_generated_keyframes,
                decode_with_keyframes=a.decode_with_keyframes, chunk_config=chunk_config,
            )
            decoded = list(chunks)  # forces every chunk through denoise + video/audio decode
            torch.cuda.synchronize()
        keep["last"] = decoded
        return {"frames": int(num_frames), "chunks": len(decoded)}

    runs = gmb_video.timed_loop(generate, sampler, args.warmup, args.runs)

    # Write the last clip with the official encoder (untimed).
    try:
        D.encode_media_segments(iter(keep["last"]), fps=a.frame_rate, output_path=os.path.splitext(args.out)[0] + ".mp4",
                                video_chunks_number=None, color_space=hdr, video_marker=None, audio_marker=None)
    except Exception as exc:  # noqa: BLE001
        print("mp4 write skipped:", exc, flush=True)

    payload = {
        "case": args.case,
        "harness": "gomodel-bench/video/run_ltx.py",
        "harness_commit": os.environ.get("GMB_HARNESS_COMMIT"),
        "engine": {"name": "ltx-pipelines (Lightricks/LTX-2)", "revision": os.environ.get("GMB_LTX_COMMIT")},
        "ltx_argv": ltx_argv,
        "workload": {"width": a.width, "height": a.height, "num_frames": a.num_frames, "fps": a.frame_rate,
                     "seed": a.seed, "quantization": str(a.quantization), "offload": str(a.offload_mode)},
        "build_s": round(build_s, 2),
        "build_peaks": build_peaks,
        "runs": runs,
        "summary": gmb_video.summarize(runs),
        "env": env,
        "timing_scope": "stream_chunks() until every chunk is denoised and decoded (video frames + audio waveform, in device memory); MP4 encode excluded",
        "vram_basis": "NVML device memory used (whole GPU), sampled every 50 ms during each run",
        "host_ram_basis": "RSS of the benchmark process tree (includes pinned host buffers), sampled every 50 ms",
    }
    gmb_video.write_result(args.out, payload)
    print(json.dumps(payload["summary"]), flush=True)


if __name__ == "__main__":
    main()