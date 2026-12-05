#!/usr/bin/env python3
"""gomodel-bench image runner for Diffusers pipelines (pinned in setup.sh).

  HF_HOME=/workspace/hf python run_diffusers.py --model qwen-image-2.1-turbo --out results/<file>.json

Loads the pinned snapshot (HF_HUB_OFFLINE=1), runs 2 untimed warm-up images, then one timed image per prompt in
prompts.json (8), batch 1, at 1024x1024 with the publisher's recommended steps/guidance and no prompt expansion.
Each timed sample is wall time from the pipeline call to the decoded PIL image in host memory (text encoding,
denoising, VAE decode included; PNG save excluded). Device memory is the NVML `used` peak (GPU 0, all processes)
sampled every 10 ms across the timed runs; host RAM is the peak RSS of this process.
"""
import argparse, gc, json, os, sys, time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gmb_image as G

BF16 = torch.bfloat16
MODELS = {
    "qwen-image-2.1-turbo": dict(repo="Qwen/Qwen-Image-2.1-Turbo", rev="fc13ba1986fcb905854dc8de2f52eee395f49b5b",
        cls="QwenImage21Pipeline", load=dict(torch_dtype=BF16), call=dict(use_kv_cache=True),
        steps="8 (checkpoint schedule)", cfg="none (true_cfg_scale 1.0)", workload="img-t2i-1024-b1-s8-nocfg-gmb8v1"),
    "qwen-image-2.1": dict(repo="Qwen/Qwen-Image-2.1", rev="d26bb61231c349cf6b7896fa83353113880e1ba3",
        cls="QwenImage21Pipeline", load=dict(torch_dtype=BF16), call=dict(num_inference_steps=40, use_kv_cache=True),
        steps="40", cfg="none (true_cfg_scale 1.0, pipeline default)", workload="img-t2i-1024-b1-s40-nocfg-gmb8v1"),
    "krea-2-turbo": dict(repo="krea/Krea-2-Turbo", rev="98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7",
        cls="Krea2Pipeline", load=dict(torch_dtype=BF16), call=dict(num_inference_steps=8, guidance_scale=0.0),
        steps="8", cfg="none (guidance_scale 0.0, Krea convention)", workload="img-t2i-1024-b1-s8-nocfg-gmb8v1"),
    "moss-image-sft": dict(repo="OpenMOSS-Team/MOSS-Image-SFT", rev="f972bd4b4b9e3852133cc5da954d87bc32cd8fb9",
        cls="moss", load=dict(custom_pipeline="pipeline_moss_image", trust_remote_code=True,
                               torch_dtype={"default": BF16, "vae": torch.float32}),
        call=dict(num_inference_steps=50, guidance_scale=3.0, uncond_skip_layers=[22]),
        steps="50", cfg="3.0 (negative branch skips layer 22)", workload="img-t2i-1024-b1-s50-cfg3-gmb8v1"),
    "fibo-2.0-edit-turbo": dict(repo="briaai/Fibo-2.0-edit-turbo", rev="f14db8d1c94a314a5cb803d2fafb9db5664e1ddc",
        cls="BriaFibo2Pipeline", load=dict(torch_dtype=BF16), call=dict(num_inference_steps=4, guidance_scale=1.0),
        edit=True, steps="4", cfg="none (guidance_scale 1.0)", workload="img-edit-1024-b1-s4-nocfg-gmb8v1"),
    "flux-3-image-klein": dict(repo="black-forest-labs/flux-3-image-klein", rev="3b767ff9b5261d71645e2ec49d87d298d955238d",
        cls="modular", pop=["prompt_upsampler"], dtype={"vae": torch.float32, "default": BF16}, call=dict(),
        steps="16 (distilled default)", cfg="none (distilled)", workload="img-t2i-1024-b1-s16-nocfg-gmb8v1"),
    "p-image-oss": dict(repo="PrunaAI/P-Image-OSS", rev="e6030847022639fea1ca0a52cf7f945ba5ae8d07",
        cls="modular", pop=["prompt_upsampler"], dtype=BF16, call=dict(),
        steps="8 (checkpoint sigmas)", cfg="none (distilled)", workload="img-t2i-1024-b1-s8-nocfg-canvas4mp-gmb8v1"),
    "minimax-h3-image": dict(repo="MiniMaxAI/MiniMax-H3-Image", rev="8ced60068623def5b74b4d10558117cb61d6482d",
        cls="modular", pop=[], dtype=BF16, call=dict(),
        steps="6 (checkpoint sigmas)", cfg="none (distilled)", workload="img-t2i-1024-b1-s6-nocfg-canvas4mp-gmb8v1"),
}


def snapshot_dir(repo, rev):
    from huggingface_hub.constants import HF_HUB_CACHE
    d = os.path.join(HF_HUB_CACHE, "models--" + repo.replace("/", "--"), "snapshots", rev)
    assert os.path.isdir(d), f"pinned snapshot missing: {d} (run fetch.sh)"
    return d


def local_modular_dir(repo, rev):
    """Modular pipelines name their components by repo id; point them at the pinned local snapshot instead so
    loading is offline and cannot drift to a newer revision."""
    import json as _json
    snap = snapshot_dir(repo, rev)
    idx = _json.load(open(os.path.join(snap, "modular_model_index.json")))
    for k, v in idx.items():
        if isinstance(v, list) and len(v) == 3 and isinstance(v[2], dict) and v[2].get("pretrained_model_name_or_path") == repo:
            v[2]["pretrained_model_name_or_path"] = snap
            v[2]["revision"] = None
    d = os.path.join("/tmp", "gmb-modular", repo.replace("/", "--"))
    os.makedirs(d, exist_ok=True)
    _json.dump(idx, open(os.path.join(d, "modular_model_index.json"), "w"), indent=1)
    return d


def group_offload(module, name, mode):
    from diffusers.hooks import apply_group_offloading
    apply_group_offloading(module, onload_device=torch.device("cuda"), offload_device=torch.device("cpu"),
                           offload_type=mode, num_blocks_per_group=1 if mode == "block_level" else None,
                           use_stream=True)
    print(f"group offload ({mode}, use_stream) on {name}", flush=True)


def build(key, m, offload):
    import diffusers
    t0 = time.perf_counter()
    if m["cls"] == "modular":
        from diffusers import ModularPipeline, ComponentsManager
        local = local_modular_dir(m["repo"], m["rev"])
        blocks = ModularPipeline.from_pretrained(local).blocks
        for p in m["pop"]:
            blocks.sub_blocks.pop(p)
        cm = None
        if offload == "model":
            cm = ComponentsManager(); cm.enable_auto_cpu_offload(device="cuda")
        pipe = blocks.init_pipeline(local, components_manager=cm)
        pipe.load_components(dtype=m["dtype"])
        if offload == "none":
            pipe.to("cuda")
        elif offload in ("te-group", "group-block", "group-leaf"):
            mode = "leaf_level" if offload == "group-leaf" else "block_level"
            streamed = ("text_encoder",) if offload == "te-group" else ("transformer", "text_encoder")
            for name in streamed:
                mod = getattr(pipe, name, None)
                if mod is not None:
                    group_offload(mod, name, "leaf_level" if name == "text_encoder" else mode)
            for name in pipe.components:
                mod = getattr(pipe, name, None)
                if isinstance(mod, torch.nn.Module) and name not in streamed:
                    mod.to("cuda")
    else:
        if m["cls"] == "moss":
            # the custom pipeline code is resolved through the Hub API even when cached, so this one loads online,
            # pinned to the same revision for weights and code
            os.environ["HF_HUB_OFFLINE"] = "0"
            import huggingface_hub.constants as hc; hc.HF_HUB_OFFLINE = False
            pipe = diffusers.DiffusionPipeline.from_pretrained(m["repo"], revision=m["rev"], custom_revision=m["rev"], **m["load"])
            pipe.scheduler = type(pipe.scheduler).from_config(pipe.scheduler.config)
        else:
            pipe = getattr(diffusers, m["cls"]).from_pretrained(m["repo"], **m["load"])
        if offload == "none":
            pipe.to("cuda")
        elif offload == "model":
            pipe.enable_model_cpu_offload()
        else:
            mode = "leaf_level" if offload == "group-leaf" else "block_level"
            streamed = ("text_encoder",) if offload == "te-group" else ("transformer", "text_encoder")
            for name in streamed:
                # text encoders (transformers models) nest their layers below the top level, where block-level
                # grouping would move the whole language model as one group: stream them leaf by leaf instead
                group_offload(getattr(pipe, name), name, "leaf_level" if name == "text_encoder" else mode)
            for name, mod in pipe.components.items():
                if isinstance(mod, torch.nn.Module) and name not in streamed:
                    mod.to("cuda")
    torch.cuda.synchronize()
    return pipe, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--offload", default="none", choices=["none", "model", "te-group", "group-block", "group-leaf"],
                    help="none: everything on the GPU; model: enable_model_cpu_offload / ComponentsManager auto offload; "
                         "te-group: text encoder streamed from pinned host memory with group offloading (leaf level, CUDA "
                         "stream), everything else resident on the GPU; group-block/group-leaf: transformer streamed too "
                         "(block or leaf level)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--images", default=None, help="directory for the timed outputs (PNG, saved after timing)")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--warmup", type=int, default=2)
    a = ap.parse_args()
    m = MODELS[a.model]
    P = G.load_prompts()
    snap = snapshot_dir(m["repo"], m["rev"])
    assert os.path.basename(snap) == m["rev"], f"snapshot {snap} is not the pinned revision {m['rev']}"

    host = G.host_info(); gpu = G.gpu_info()
    sampler = G.Sampler(interval_ms=10)
    pipe, load_s = build(a.model, m, a.offload)
    load_mem = sampler.snapshot()
    print(f"loaded in {load_s:.1f}s; device used {load_mem['device_used_peak_gib']:.2f} GiB", flush=True)

    edit_src = None
    if m.get("edit"):
        from PIL import Image
        p = os.path.join(G.HERE, "input", "edit_source_1024.png")
        if not os.path.exists(p):
            import subprocess; subprocess.check_call([sys.executable, os.path.join(G.HERE, "input", "make_edit_source.py"), p])
        edit_src = Image.open(p).convert("RGB")
        fonts = [os.path.join(snap, "fonts", f) for f in ("Aileron-Regular.otf", "DejaVuSans.ttf")]

    def run(i, text, seed):
        kw = dict(m["call"])
        g = torch.Generator("cpu").manual_seed(seed)
        if m["cls"] == "modular":
            return pipe(prompt=text, height=a.size, width=a.size, generator=g, output="images")[0]
        if edit_src is not None:
            return pipe(prompt=text, image=edit_src, fonts=fonts, generator=g, **kw).images[0]
        return pipe(prompt=text, height=a.size, width=a.size, generator=g, **kw).images[0]

    if edit_src is not None:
        texts = [(t, 2001 + i) for i, t in enumerate(P["edit"]["instructions"])]
    else:
        texts = [(p["text"], p["seed"]) for p in P["prompts"]]

    warm = []
    for w in range(a.warmup):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        run(-1, texts[w % len(texts)][0], 9000 + w)
        torch.cuda.synchronize(); warm.append(time.perf_counter() - t0)
        print(f"warm-up {w}: {warm[-1]:.3f}s", flush=True)

    sampler.reset()
    samples, images = [], []
    for i, (text, seed) in enumerate(texts):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        img = run(i, text, seed)
        dt = time.perf_counter() - t0
        samples.append(dt); images.append(img)
        print(f"timed {i}: {dt:.3f}s {img.size}", flush=True)
    mem = sampler.snapshot(); sampler.stop()
    if a.images:
        os.makedirs(a.images, exist_ok=True)
        for i, img in enumerate(images):
            img.save(os.path.join(a.images, f"{a.model}-{i}.png"))

    import diffusers, transformers
    res = {
        "model": a.model, "repo": m["repo"], "weights_revision": m["rev"], "engine": "diffusers",
        "engine_version": diffusers.__version__, "engine_commit": "f982295e2833b737f19b48de06cf1311aafb7462",
        "transformers": transformers.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
        "workload_id": m["workload"], "workload": {"task": "edit" if edit_src is not None else "t2i",
            "width": a.size, "height": a.size, "batch": 1, "steps": m["steps"], "guidance": m["cfg"],
            "prompt_set": P["id"], "prompt_expansion": "off", "warmup_images": a.warmup, "timed_images": len(samples),
            "call_kwargs": {k: v for k, v in m["call"].items()}, "output_size": list(images[0].size)},
        "offload": a.offload, "dtype": "bf16" if m.get("dtype", BF16) is BF16 else str(m.get("dtype", m.get("load", {}).get("torch_dtype"))),
        "samples_s": samples, "warmup_s": warm, "summary": G.summarize(samples),
        "memory": mem | {"basis": "NVML device memory used (GPU 0, all processes), peak of 10 ms samples over the timed runs; host = peak RSS of this process (50 ms samples)",
                         "after_load_device_used_gib": load_mem["device_used_peak_gib"]},
        "load_s": load_s, "load_basis": "from_pretrained + device placement, warm page cache unknown",
        "gpu": gpu, "host": host, "harness_commit": G.harness_commit(), "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "argv": sys.argv,
    }
    G.write_result(a.out, res)


if __name__ == "__main__":
    main()