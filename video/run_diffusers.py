"""gomodel-bench video runner for Diffusers pipelines (one process, warm-up runs then timed runs).

Cases follow the publisher's documented recipe for a 24-32 GB card, unchanged:
  minimax-h3-int8         MiniMax-H3 t2va, Diffusers "consumer card" recipe (minus its low_cpu_mem_usage=False, which
                          this Diffusers commit rejects together with quantization; lm_head on the GPU, see below): torchao int8 weight-only transformer
                          and text encoder, transformer blocks streamed from CPU (group offload), VAEs on GPU.
  minimax-h3-bf16-offload MiniMax-H3 t2va in BF16: same streaming (transformer block-level, text encoder leaf-level
                          group offload) without quantization.
  pika-h3-flex            Pika H3 Flex t2va (FL2VA adapter, six steps): Pika's Diffusers example recipe (transformer
                          blocks streamed, text encoder Accelerate cpu_offload, VAEs fp32), base components loaded from
                          MiniMaxAI/MiniMax-H3 as in the Diffusers "Reusing a loaded MiniMax-H3" recipe.
  wan22-ti2v-5b(-offload) Wan2.2 TI2V-5B t2v, model-card example (VAE fp32, bf16 pipeline on GPU; -offload adds
                          enable_model_cpu_offload; -offload-vaetiling also vae.enable_tiling()), 50 steps, guidance 5.0,
                          card's negative prompt.
  kandinsky-vsr2-x2       Kandinsky 6.0 VSR 2.0 distilled (2 steps), model-card recipe (model CPU offload, flex attention,
                          compiled repeated blocks), x2 on a fixed 121-frame 640x352 clip.

Timing: wall clock from the pipeline call to decoded frames (and audio) on the host; MP4 encoding is excluded.
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gmb_video  # noqa: E402

MINIMAX_REPO = "MiniMaxAI/MiniMax-H3"
MINIMAX_REV = "12253298adb81e36757eabebb81d2ba1c0cc70cc"
PIKA_REPO = "Pika-Labs/Pika-H3-Flex"
PIKA_REV = "ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56"
KVSR_REPO = "kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers"
KVSR_REV = "8e0e442f31ddb946d5249da15f4d4ab1eff3bbb4"
WAN_REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
WAN_REV = "b8fff7315c768468a5333511427288870b2e9635"
# Negative prompt from the Wan2.2-TI2V-5B-Diffusers model card example.
WAN_NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
                "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")

HERE = os.path.dirname(os.path.abspath(__file__))


def pinned(repo, rev):
    """Local snapshot directory of repo@rev when it is cached, else the hub id.

    download.sh fetches only the Diffusers layout of these repos; recent huggingface_hub refuses such partial
    snapshots when offline (IncompleteSnapshotError), so the modular pipelines are loaded from the snapshot path.
    """
    d = os.path.join(os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub")),
                     "models--" + repo.replace("/", "--"), "snapshots", rev)
    return (d, {}) if os.path.isdir(d) else (repo, {"revision": rev})


def read_prompt():
    with open(os.path.join(HERE, "prompts", "t2va.txt"), encoding="utf-8") as f:
        return f.read().strip()


def build_minimax_int8():
    from diffusers import MiniMaxH3Transformer3DModel, ModularPipeline, TorchAoConfig
    from diffusers.hooks import apply_group_offloading
    from torchao.quantization import Int8WeightOnlyConfig
    from transformers import Qwen3VLForConditionalGeneration
    from transformers import TorchAoConfig as TransformersTorchAoConfig

    src, rev = pinned(MINIMAX_REPO, MINIMAX_REV)
    pipe = ModularPipeline.from_pretrained(src, **rev)
    pipe.update_components(
        transformer=MiniMaxH3Transformer3DModel.from_pretrained(
            src, subfolder="transformer", **rev, dtype=torch.bfloat16,
            quantization_config=TorchAoConfig(
                Int8WeightOnlyConfig(version=2),
                modules_to_not_convert=[
                    "proj_in", "audio_proj_in", "context_embedder", "time_embedder", "time_proj",
                    "token_refiner", "norm_out", "proj_out", "audio_proj_out",
                ],
            ),
        ),
        text_encoder=Qwen3VLForConditionalGeneration.from_pretrained(
            src, subfolder="text_encoder", **rev, dtype=torch.bfloat16,
            quantization_config=TransformersTorchAoConfig(
                Int8WeightOnlyConfig(version=2),
                modules_to_not_convert=["model.visual", "model.language_model.embed_tokens",
                                        "model.language_model.norm", "lm_head"],
            ),
        ),
    )
    pipe.load_components(workflow="t2va", dtype=torch.bfloat16, **rev)
    pipe.transformer.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    offload = dict(onload_device=torch.device("cuda"), offload_device=torch.device("cpu"), use_stream=True)
    pipe.transformer.enable_group_offload(offload_type="block_level", num_blocks_per_group=1, **offload)
    apply_group_offloading(pipe.text_encoder.model, offload_type="leaf_level", **offload)
    # The docs recipe offloads only text_encoder.model; Qwen3VLForConditionalGeneration.forward (transformers 5.15)
    # still applies lm_head to the last position, so the 1.5 GB head is placed on the GPU instead of left on the CPU.
    pipe.text_encoder.lm_head.to("cuda")
    pipe.vae.to("cuda")
    pipe.audio_vae.to("cuda")
    return pipe


def build_minimax_bf16_offload():
    from diffusers import ModularPipeline
    from diffusers.hooks import apply_group_offloading

    src, rev = pinned(MINIMAX_REPO, MINIMAX_REV)
    pipe = ModularPipeline.from_pretrained(src, **rev)
    pipe.load_components(workflow="t2va", dtype=torch.bfloat16, **rev)
    pipe.transformer.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    offload = dict(onload_device=torch.device("cuda"), offload_device=torch.device("cpu"), use_stream=True)
    pipe.transformer.enable_group_offload(offload_type="block_level", num_blocks_per_group=1, **offload)
    apply_group_offloading(pipe.text_encoder.model, offload_type="leaf_level", **offload)
    # The docs recipe offloads only text_encoder.model; Qwen3VLForConditionalGeneration.forward (transformers 5.15)
    # still applies lm_head to the last position, so the 1.5 GB head is placed on the GPU instead of left on the CPU.
    pipe.text_encoder.lm_head.to("cuda")
    pipe.vae.to("cuda")
    pipe.audio_vae.to("cuda")
    return pipe


def build_pika():
    from accelerate import cpu_offload
    from accelerate.hooks import remove_hook_from_module
    from diffusers import ComponentsManager, ModularPipeline

    dtype = {"vae": torch.float32, "audio_vae": torch.float32, "default": torch.bfloat16}
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    manager = ComponentsManager()
    manager.enable_auto_cpu_offload(device="cuda:0", offload_strategy=lambda hooks, *a, **k: hooks)
    msrc, mrev = pinned(MINIMAX_REPO, MINIMAX_REV)
    psrc, prev = pinned(PIKA_REPO, PIKA_REV)
    minimax = ModularPipeline.from_pretrained(msrc, **mrev, workflow="t2va",
                                              components_manager=manager, collection="minimax-h3")
    minimax.load_components(dtype=dtype, **mrev)
    pika = ModularPipeline.from_pretrained(psrc, **prev, workflow="t2va",
                                           components_manager=manager, collection="pika-h3-flex")
    pika.load_components(names=["scheduler", "audio_scheduler"], **prev)
    shared = ["text_encoder", "tokenizer", "processor", "vae", "audio_vae", "transformer"]
    pika.update_components(**{n: manager.get_one(name=n, collection="minimax-h3") for n in shared})
    pika.load_lora_weights(psrc, **prev, weight_name="fl2va/adapter.safetensors")
    # Pika example, --text-encoder-offload: let Accelerate stream the encoder's computation layers.
    remove_hook_from_module(pika.text_encoder)
    cpu_offload(pika.text_encoder.model, execution_device=torch.device("cuda:0"))
    pika.text_encoder.lm_head.to("cuda:0")  # applied by the encoder's forward (transformers 5.15); see build_minimax_int8
    transformer = pika.transformer

    def release_other_components(module, inputs):
        for hook in manager.model_hooks:
            if hook.model is not module and hook.model.device.type == "cuda":
                hook.offload()

    transformer.register_forward_pre_hook(release_other_components, prepend=True)
    transformer.enable_group_offload(
        onload_device=torch.device("cuda:0"), offload_device=torch.device("cpu"),
        offload_type="block_level", num_blocks_per_group=1, use_stream=True, record_stream=False,
    )
    return pika


def build_kvsr():
    from diffusers import Kandinsky6SRPipeline

    torch._inductor.config.max_autotune = True
    pipe = Kandinsky6SRPipeline.from_pretrained(KVSR_REPO, revision=KVSR_REV, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    pipe.transformer.set_attention_backend("flex")
    pipe.transformer.compile_repeated_blocks(fullgraph=True)
    return pipe


def build_wan(offload, vae_tiling=False):
    from diffusers import AutoencoderKLWan, WanPipeline

    vae = AutoencoderKLWan.from_pretrained(WAN_REPO, subfolder="vae", revision=WAN_REV, torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(WAN_REPO, revision=WAN_REV, vae=vae, torch_dtype=torch.bfloat16)
    if offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    if vae_tiling:  # Diffusers' AutoencoderKLWan spatial tiling, the usual switch for 24 GB cards at 720p
        pipe.vae.enable_tiling()
    return pipe


CASES = {
    "wan22-ti2v-5b": dict(build=lambda: build_wan(False), kind="wan", steps=50),
    "wan22-ti2v-5b-offload": dict(build=lambda: build_wan(True), kind="wan", steps=50),
    "wan22-ti2v-5b-offload-vaetiling": dict(build=lambda: build_wan(True, vae_tiling=True), kind="wan", steps=50),
    "minimax-h3-int8": dict(build=build_minimax_int8, kind="t2va", steps=50),
    "minimax-h3-bf16-offload": dict(build=build_minimax_bf16_offload, kind="t2va", steps=50),
    "pika-h3-flex": dict(build=build_pika, kind="t2va", steps=6),
    "kandinsky-vsr2-x2": dict(build=build_kvsr, kind="vsr", scale=2),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=sorted(CASES))
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--width", type=int, default=1344)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--num-frames", type=int, default=124)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vsr-input", default=os.path.join(HERE, "inputs", "vsr_640x352_121f.npy"))
    ap.add_argument("--out", required=True, help="results JSON path")
    args = ap.parse_args()
    case = CASES[args.case]

    out_dir = os.path.dirname(os.path.abspath(args.out))
    env = gmb_video.capture_env(os.path.join(out_dir, "env-" + args.case))
    sampler = gmb_video.DeviceHostSampler()
    sampler.start()
    t0 = time.perf_counter()
    pipe = case["build"]()
    torch.cuda.synchronize()
    build_s = time.perf_counter() - t0
    build_peaks = sampler.stop()
    print(json.dumps({"build_s": round(build_s, 2), **build_peaks}), flush=True)

    keep = {}
    if case["kind"] == "t2va":
        prompt = read_prompt()

        def generate(i):
            res = pipe(prompt=prompt, height=args.height, width=args.width, num_frames=args.num_frames,
                       generator=torch.Generator("cuda").manual_seed(args.seed) if args.case == "pika-h3-flex"
                       else torch.Generator().manual_seed(args.seed),
                       output=["videos", "audio", "sampling_rate"])
            frames = res["videos"][0]
            audio = res["audio"][0].detach().float().cpu()
            keep["last"] = (frames, audio, res["sampling_rate"])
            w, h = frames[0].size
            return {"frames": len(frames), "width": w, "height": h, "audio_samples": int(audio.shape[-1])}
    elif case["kind"] == "wan":
        prompt = read_prompt()

        def generate(i):
            frames = pipe(prompt=prompt, negative_prompt=WAN_NEGATIVE, height=args.height, width=args.width,
                          num_frames=args.num_frames, guidance_scale=5.0, num_inference_steps=50,
                          generator=torch.Generator("cuda").manual_seed(args.seed)).frames[0]
            keep["last"] = (frames, None, None)
            return {"frames": len(frames), "height": int(frames[0].shape[0]) if hasattr(frames[0], "shape") else None}
    else:
        video = np.load(args.vsr_input)

        def generate(i):
            out = pipe(video=[__import__("PIL.Image").Image.fromarray(f) for f in video],
                       resolution_scale=case["scale"], num_inference_steps=2,
                       generator=torch.Generator("cuda").manual_seed(1137))
            frames = out.frames[0]
            keep["last"] = (frames, None, None)
            w, h = frames[0].size
            return {"frames": len(frames), "width": w, "height": h}

    runs = gmb_video.timed_loop(generate, sampler, args.warmup, args.runs)

    from diffusers.utils.export_utils import encode_video, export_to_video
    frames, audio, sr = keep["last"]
    mp4 = os.path.splitext(args.out)[0] + ".mp4"
    if audio is not None:
        encode_video(frames, fps=24, output_path=mp4, audio=audio, audio_sample_rate=sr)
    else:
        export_to_video(frames, mp4, fps=24)

    import diffusers
    payload = {
        "case": args.case,
        "harness": "gomodel-bench/video/run_diffusers.py",
        "harness_commit": os.environ.get("GMB_HARNESS_COMMIT"),
        "engine": {"name": "diffusers", "version": diffusers.__version__,
                   "revision": os.environ.get("GMB_DIFFUSERS_COMMIT")},
        "weights": {"minimax": f"{MINIMAX_REPO}@{MINIMAX_REV}", "pika": f"{PIKA_REPO}@{PIKA_REV}",
                    "kandinsky_vsr": f"{KVSR_REPO}@{KVSR_REV}", "wan": f"{WAN_REPO}@{WAN_REV}"},
        "workload": {"width": args.width, "height": args.height, "num_frames": args.num_frames, "fps": 24,
                     "steps": case.get("steps"), "seed": args.seed, "scale": case.get("scale")},
        "build_s": round(build_s, 2),
        "build_peaks": build_peaks,
        "runs": runs,
        "summary": gmb_video.summarize(runs),
        "env": env,
        "timing_scope": "pipeline call to decoded frames (and audio) on host; MP4 encode excluded",
        "vram_basis": "NVML device memory used (whole GPU), sampled every 50 ms during each run",
        "host_ram_basis": "RSS of the benchmark process tree (includes pinned host buffers), sampled every 50 ms",
    }
    gmb_video.write_result(args.out, payload)
    print(json.dumps(payload["summary"]), flush=True)


if __name__ == "__main__":
    main()