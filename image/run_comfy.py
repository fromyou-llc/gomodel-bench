#!/usr/bin/env python3
"""gomodel-bench image runner for ComfyUI (release pinned in setup.sh), with the model packs the Comfy templates load.

  HF_HOME=/workspace/hf python run_comfy.py --model comfy-krea-2-turbo --out results/<file>.json

Starts ComfyUI with its default flags, links the pinned pack snapshots in through extra_model_paths.yaml, queues
2 untimed warm-up prompts, then one timed prompt per entry in prompts.json (8), batch 1, 1024x1024, at the
publisher's recommended steps/guidance with no prompt expansion. A timed sample is wall time from POST /prompt
to ComfyUI's "execution_success" for that prompt, with the graph ending in GMBHostImage (decoded image copied
to host memory as uint8; no PNG encoding). Device memory is the NVML `used` peak over the timed runs; host RAM is
the peak RSS of the ComfyUI process tree.
"""
import argparse, json, os, shutil, socket, subprocess, sys, time, urllib.error, urllib.request, uuid

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gmb_image as G
import websocket  # websocket-client

PACKS = {  # repo -> pinned revision
    "Comfy-Org/Qwen-Image-2.1": "aacf31a6d48e707f352ecba714cee0680da3479b",
    "Comfy-Org/Krea-2": "588feaf955b08b9ac4723eeb751752ab045dba71",
    "black-forest-labs/flux-3-image-klein-comfy": "09192d1abae1e57e1a2fcbc5b701cd1d9e2abd51",
    "Comfy-Org/MOSS-Image": "2929efe3cdd506c0a430bcfca70a9a8d805cc095",
    "Comfy-Org/Fibo-2.0": "4742d4bec410034142c8e65559e5f00c6f29eccb",
    "PrunaAI/P-Image-OSS-Comfy": "177745a635feb2f0adf3db3693297cb63fea3dda",
    "Comfy-Org/MiniMax-H3-Image": "a70325ac34ca5c0c83df578bb5e02237460c1d8d",
    "Comfy-Org/Ming-Image": "6d403d8d73dcad7de33d60c856ceeb1e6a90e591",
}


class Graph:
    def __init__(self):
        self.nodes, self.n = {}, 0

    def add(self, cls, **inputs):
        self.n += 1
        nid = str(self.n)
        self.nodes[nid] = {"class_type": cls, "inputs": inputs}
        return lambda i=0: [nid, i]


def loaders(g, unet, clip, clip_type, vae, unet_dtype="default"):
    m = g.add("UNETLoader", unet_name=unet, weight_dtype=unet_dtype)()
    c = g.add("CLIPLoader", clip_name=clip, type=clip_type, device="default")()
    v = g.add("VAELoader", vae_name=vae)()
    return m, c, v


def ksampler_graph(g, model, pos, neg, latent, vae, seed, steps, cfg, sampler="euler", scheduler="simple"):
    s = g.add("KSampler", model=model, seed=seed, steps=steps, cfg=cfg, sampler_name=sampler, scheduler=scheduler,
              positive=pos, negative=neg, latent_image=latent, denoise=1.0)()
    return g.add("VAEDecode", samples=s, vae=vae)()


def custom_graph(g, model, guider, sigmas_str, latent, vae, seed, sampler="euler"):
    noise = g.add("RandomNoise", noise_seed=seed)()
    samp = g.add("KSamplerSelect", sampler_name=sampler)()
    sig = g.add("ManualSigmas", sigmas=sigmas_str)()
    out = g.add("SamplerCustomAdvanced", noise=noise, guider=guider, sampler=samp, sigmas=sig, latent_image=latent)()
    return g.add("VAEDecode", samples=out, vae=vae)()


def scale_to(g, img, size):
    return g.add("ImageScale", image=img, upscale_method="lanczos", width=size, height=size, crop="disabled")()


# Each builder returns the decoded IMAGE output of a 1-image graph.
def b_qwen21(turbo):
    def build(g, text, seed, size, edit_img):
        m, c, v = loaders(g, "qwen_image_2.1_turbo_int8_convrot.safetensors" if turbo else "qwen_image_2.1_int8_convrot.safetensors",
                          "qwen3vl_8b_int8_convrot.safetensors", "qwen_image", "qwen_image_2.1_vae_bf16.safetensors")
        m = g.add("QwenImage21Cache", model=m, device="auto", dtype="default")()
        enc = g.add("TextEncodeQwenImage21", clip=c, vae=v, prompt=text, negative_prompt="", resolution=1024)  # T2I: no reference images
        lat = g.add("EmptyLatentImage", width=size, height=size, batch_size=1)()
        if turbo:  # the checkpoint's 8-step schedule, as in the Comfy template
            guider = g.add("CFGGuider", model=m, positive=enc(0), negative=enc(1), cfg=1.0)()
            return custom_graph(g, m, guider, "1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0", lat, v, seed)
        return ksampler_graph(g, m, enc(0), enc(1), lat, v, seed, 40, 1.0)
    return build


def b_krea(g, text, seed, size, edit_img):
    m, c, v = loaders(g, "krea2_turbo_fp8_scaled.safetensors", "qwen3vl_4b_fp8_scaled.safetensors", "krea2", "qwen_image_vae.safetensors")
    pos = g.add("CLIPTextEncode", clip=c, text=text)()
    neg = g.add("ConditioningZeroOut", conditioning=pos)()
    lat = g.add("EmptyLatentImage", width=size, height=size, batch_size=1)()
    return ksampler_graph(g, m, pos, neg, lat, v, seed, 8, 1.0)


def b_flux3(g, text, seed, size, edit_img):
    m, c, v = loaders(g, "flux3-image-klein-int8-convrot.safetensors", "qwen3vl_4b_int8_convrot.safetensors", "flux3", "flux2-vae.safetensors")
    pos = g.add("CLIPTextEncode", clip=c, text=text)()
    neg = g.add("CLIPTextEncode", clip=c, text="")()
    lat = g.add("EmptyFlux2LatentImage", width=size, height=size, batch_size=1)()
    return ksampler_graph(g, m, pos, neg, lat, v, seed, 16, 1.0, sampler="er_sde")


def b_moss(g, text, seed, size, edit_img):
    m, c, v = loaders(g, "moss_image_sft_int8_convrot.safetensors", "qwen3.5_9b_w4a8_gptq.safetensors", "moss_image", "flux2-vae_small.safetensors")
    m = g.add("SkipLayerGuidanceDiTSimple", model=m, double_layers="", single_layers="22", start_percent=0.0, end_percent=1.0)()
    pos = g.add("CLIPTextEncode", clip=c, text=text)()
    neg = g.add("CLIPTextEncode", clip=c, text="")()
    lat = g.add("EmptyFlux2LatentImage", width=size, height=size, batch_size=1)()
    return ksampler_graph(g, m, pos, neg, lat, v, seed, 50, 3.0)


def b_fibo(g, text, seed, size, edit_img):
    m, c, v = loaders(g, "fibo2_edit_turbo_int8_convrot.safetensors", "qwen3vl_4b_bf16.safetensors", "fibo2", "flux2-vae.safetensors")
    img = g.add("LoadImage", image=edit_img)()
    enc = g.add("TextEncodeFibo2", clip=c, vae=v, prompt=text, negative_prompt="", width=size, height=size, batch_size=1,
                **{"images.image_1": img})
    return ksampler_graph(g, m, enc(0), enc(1), enc(2), v, seed, 4, 1.0)


def b_pimage(g, text, seed, size, edit_img):
    m, c, v = loaders(g, "p-image-oss_w4a8.safetensors", "p-image-oss_text_encoder_w4a8.safetensors", "minimax", "p-image-oss_vae_bf16.safetensors")
    m = g.add("MiniMaxH3SigmaShift", model=m, shift_video=1.0, shift_audio=1.0)()
    enc = g.add("PH3ImageConditioning", clip=c, vae=v, prompt=text, width=2048, height=2048)  # 4 MP canvas (pipeline default)
    guider = g.add("BasicGuider", model=m, conditioning=enc(0))()
    img = custom_graph(g, m, guider, "1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0", enc(1), v, seed)
    return scale_to(g, img, size)


def b_h3(g, text, seed, size, edit_img):
    m, c, v = loaders(g, "minimax_h3_image_pruned_int8_convrot.safetensors", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "minimax", "minimax_h3_image_vae_fp16.safetensors")
    enc = g.add("MiniMaxH3ImageConditioning", clip=c, vae=v, prompt=text, width=2048, height=2048)  # 4 MP canvas (pipeline default)
    neg = g.add("ConditioningZeroOut", conditioning=enc(0))()
    img = ksampler_graph(g, m, enc(0), neg, enc(1), v, seed, 6, 1.0)
    return scale_to(g, img, size)


def b_ming(g, text, seed, size, edit_img):
    m, c, v = loaders(g, "ming_image_0.2_design_int8_convrot.safetensors", "ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors", "qwen_image", "ming_image_vae_bf16.safetensors")
    m = g.add("ModelSamplingFlux", model=m, max_shift=1.15, base_shift=0.5, width=size, height=size)()
    pos = g.add("CLIPTextEncode", clip=c, text=text)()
    guider = g.add("BasicGuider", model=m, conditioning=pos)()
    sig = g.add("BasicScheduler", model=m, scheduler="simple", steps=12, denoise=1.0)()
    noise = g.add("RandomNoise", noise_seed=seed)()
    samp = g.add("KSamplerSelect", sampler_name="euler")()
    lat = g.add("EmptyLatentImage", width=size, height=size, batch_size=1)()
    out = g.add("SamplerCustomAdvanced", noise=noise, guider=guider, sampler=samp, sigmas=sig, latent_image=lat)()
    return g.add("VAEDecode", samples=out, vae=v)()


MODELS = {
    "comfy-qwen-image-2.1-turbo": dict(b=b_qwen21(True), packs=["Comfy-Org/Qwen-Image-2.1"], hf="Qwen/Qwen-Image-2.1-Turbo",
        quant="INT8 ConvRot DiT + INT8 ConvRot Qwen3-VL-8B encoder + BF16 VAE", steps="8 (checkpoint sigmas)", cfg="none (CFGGuider 1.0)",
        workload="img-t2i-1024-b1-s8-nocfg-gmb8v1"),
    "comfy-qwen-image-2.1": dict(b=b_qwen21(False), packs=["Comfy-Org/Qwen-Image-2.1"], hf="Qwen/Qwen-Image-2.1",
        quant="INT8 ConvRot DiT + INT8 ConvRot Qwen3-VL-8B encoder + BF16 VAE", steps="40 (euler/simple)", cfg="none (cfg 1.0)",
        workload="img-t2i-1024-b1-s40-nocfg-gmb8v1"),
    "comfy-krea-2-turbo": dict(b=b_krea, packs=["Comfy-Org/Krea-2"], hf="krea/Krea-2-Turbo",
        quant="FP8 scaled DiT + FP8 scaled Qwen3-VL-4B encoder", steps="8 (euler/simple)", cfg="none (cfg 1.0)",
        workload="img-t2i-1024-b1-s8-nocfg-gmb8v1"),
    "comfy-flux-3-image-klein": dict(b=b_flux3, packs=["black-forest-labs/flux-3-image-klein-comfy"], hf="black-forest-labs/flux-3-image-klein",
        quant="INT8 ConvRot DiT + INT8 ConvRot Qwen3-VL-4B encoder", steps="16 (er_sde/simple)", cfg="none (cfg 1.0)",
        workload="img-t2i-1024-b1-s16-nocfg-gmb8v1"),
    "comfy-moss-image-sft": dict(b=b_moss, packs=["Comfy-Org/MOSS-Image"], hf="OpenMOSS-Team/MOSS-Image-SFT",
        quant="INT8 ConvRot DiT + W4A8 GPTQ Qwen3.5-9B encoder + small FLUX.2 decoder", steps="50 (euler/simple)",
        cfg="3.0, skip layer 22 on the negative branch", workload="img-t2i-1024-b1-s50-cfg3-gmb8v1"),
    "comfy-fibo-2.0-edit-turbo": dict(b=b_fibo, packs=["Comfy-Org/Fibo-2.0"], hf="briaai/Fibo-2.0-edit-turbo", edit=True,
        quant="INT8 ConvRot DiT + BF16 Qwen3-VL-4B encoder", steps="4 (euler/simple)", cfg="none (cfg 1.0)",
        workload="img-edit-1024-b1-s4-nocfg-gmb8v1"),
    "comfy-p-image-oss": dict(b=b_pimage, packs=["PrunaAI/P-Image-OSS-Comfy"], hf="PrunaAI/P-Image-OSS",
        quant="W4A8 DiT + W4A8 text encoder + BF16 VAE", steps="8 (checkpoint sigmas)", cfg="none",
        workload="img-t2i-1024-b1-s8-nocfg-canvas4mp-gmb8v1"),
    "comfy-minimax-h3-image": dict(b=b_h3, packs=["Comfy-Org/MiniMax-H3-Image"], hf="MiniMaxAI/MiniMax-H3-Image",
        quant="pruned INT8 ConvRot DiT + INT8 ConvRot Qwen3-VL-32B encoder + FP16 VAE", steps="6 (euler/simple)", cfg="none (cfg 1.0)",
        workload="img-t2i-1024-b1-s6-nocfg-canvas4mp-gmb8v1"),
    "comfy-ming-image-0.2-design": dict(b=b_ming, packs=["Comfy-Org/Ming-Image"], hf="inclusionAI/Ming-Image-0.2-Design",
        quant="INT8 ConvRot DiT + INT8 ConvRot Ling-mini-2.0 encoder + BF16 VAE", steps="12 (euler/simple)", cfg="none (BasicGuider)",
        workload="img-t2i-1024-b1-s12-nocfg-gmb8v1"),
}


def snapshot(repo):
    from huggingface_hub.constants import HF_HUB_CACHE
    d = os.path.join(HF_HUB_CACHE, "models--" + repo.replace("/", "--"), "snapshots", PACKS[repo])
    assert os.path.isdir(d), f"pinned snapshot missing: {d} (run fetch.sh)"
    return d


def http(url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{url}: HTTP {e.code}: {e.read()[:4000].decode(errors='replace')}") from None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--comfy", default="/opt/gmb/ComfyUI")
    ap.add_argument("--out", required=True)
    ap.add_argument("--images", default=None, help="save 2 extra untimed PNGs here after the timed runs")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--port", type=int, default=8188)
    ap.add_argument("--comfy-args", default="", help="extra ComfyUI flags (default: none)")
    a = ap.parse_args()
    m = MODELS[a.model]
    P = G.load_prompts()

    # model paths + helper node
    cfg = [f"gmb{i}:\n  base_path: {snapshot(r)}\n  diffusion_models: diffusion_models\n  text_encoders: text_encoders\n  vae: vae\n"
           for i, r in enumerate(m["packs"])]
    yml = os.path.join(a.comfy, "extra_model_paths.yaml")
    open(yml, "w").write("".join(cfg))
    shutil.copy(os.path.join(G.HERE, "comfy_gmb_nodes.py"), os.path.join(a.comfy, "custom_nodes", "gmb_nodes.py"))
    edit_name = None
    if m.get("edit"):
        src = os.path.join(G.HERE, "input", "edit_source_1024.png")
        if not os.path.exists(src):
            subprocess.check_call([sys.executable, os.path.join(G.HERE, "input", "make_edit_source.py"), src])
        os.makedirs(os.path.join(a.comfy, "input"), exist_ok=True)
        shutil.copy(src, os.path.join(a.comfy, "input", "gmb_edit_source_1024.png"))
        edit_name = "gmb_edit_source_1024.png"

    with socket.socket() as s:  # a leftover server on this port would receive our prompts
        if s.connect_ex(("127.0.0.1", a.port)) == 0:
            raise SystemExit(f"port {a.port} is already in use; stop the other ComfyUI first")
    host = G.host_info(); gpu = G.gpu_info()
    logf = open(os.path.splitext(a.out)[0] + ".comfy.log", "w")
    t_start = time.perf_counter()
    proc = subprocess.Popen([sys.executable, "main.py", "--listen", "127.0.0.1", "--port", str(a.port),
                             "--disable-auto-launch"] + a.comfy_args.split(), cwd=a.comfy, stdout=logf, stderr=subprocess.STDOUT)
    try:
        res = bench(a, m, P, proc, t_start, edit_name)
    finally:
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
    res["gpu"], res["host"] = gpu, host
    G.write_result(a.out, res)


def bench(a, m, P, proc, t_start, edit_name):
    sampler = G.Sampler(pids=[proc.pid], interval_ms=10)
    base = f"http://127.0.0.1:{a.port}"
    for _ in range(600):
        try:
            http(base + "/system_stats"); break
        except Exception:
            if proc.poll() is not None:
                raise SystemExit("ComfyUI exited; see log")
            time.sleep(0.5)
    server_s = time.perf_counter() - t_start
    cid = str(uuid.uuid4())
    ws = websocket.create_connection(f"ws://127.0.0.1:{a.port}/ws?clientId={cid}", timeout=3600)

    def run(text, seed, out_node="GMBHostImage"):
        g = Graph()
        img = m["b"](g, text, seed, a.size, edit_name)
        if out_node == "GMBHostImage":
            g.add("GMBHostImage", images=img)
        else:
            g.add("SaveImage", images=img, filename_prefix=out_node)
        t0 = time.perf_counter()
        pid = http(base + "/prompt", {"prompt": g.nodes, "client_id": cid})["prompt_id"]
        while True:
            msg = ws.recv()
            if not isinstance(msg, str):
                continue
            d = json.loads(msg)
            if d.get("data", {}).get("prompt_id") != pid:
                continue
            if d["type"] == "execution_success":
                return time.perf_counter() - t0
            if d["type"] in ("execution_error", "execution_interrupted"):
                raise RuntimeError(json.dumps(d)[:3000])

    texts = ([(t, 2001 + i) for i, t in enumerate(P["edit"]["instructions"])] if m.get("edit")
             else [(p["text"], p["seed"]) for p in P["prompts"]])
    warm = []
    for w in range(a.warmup):
        warm.append(run(texts[w % len(texts)][0], 9000 + w))
        print(f"warm-up {w}: {warm[-1]:.3f}s", flush=True)
    load_mem = sampler.snapshot()
    sampler.reset()
    samples = []
    for i, (text, seed) in enumerate(texts):
        samples.append(run(text, seed))
        print(f"timed {i}: {samples[-1]:.3f}s", flush=True)
    mem = sampler.snapshot()
    if a.images:
        for i in range(2):
            run(texts[i][0], texts[i][1], out_node=f"gmb_{a.model}_{i}")
        od = os.path.join(a.comfy, "output")
        os.makedirs(a.images, exist_ok=True)
        for f in os.listdir(od):
            if f.startswith(f"gmb_{a.model}_"):
                shutil.move(os.path.join(od, f), os.path.join(a.images, f))
    sampler.stop()
    commit = subprocess.check_output(["git", "-C", a.comfy, "rev-parse", "HEAD"], text=True).strip()
    tag = subprocess.run(["git", "-C", a.comfy, "describe", "--tags"], text=True, capture_output=True).stdout.strip()
    import torch
    return {
        "model": a.model, "repo": m["hf"], "packs": {r: PACKS[r] for r in m["packs"]}, "engine": "comfyui",
        "engine_version": tag, "engine_commit": commit, "torch": torch.__version__, "cuda": torch.version.cuda,
        "quant": m["quant"], "comfy_args": a.comfy_args or "(defaults)",
        "workload_id": m["workload"], "workload": {"task": "edit" if m.get("edit") else "t2i", "width": a.size, "height": a.size,
            "batch": 1, "steps": m["steps"], "guidance": m["cfg"], "prompt_set": P["id"], "prompt_expansion": "off",
            "warmup_images": a.warmup, "timed_images": len(samples)},
        "samples_s": samples, "warmup_s": warm, "summary": G.summarize(samples),
        "memory": mem | {"basis": "NVML device memory used (GPU 0, all processes), peak of 10 ms samples over the timed runs; host = peak RSS of the ComfyUI process tree (50 ms samples)",
                         "warmup_device_used_peak_gib": load_mem["device_used_peak_gib"]},
        "server_start_s": server_s, "harness_commit": G.harness_commit(),
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "argv": sys.argv,
        "graph_example": (lambda g: (m["b"](g, "<prompt>", 0, a.size, edit_name), g.nodes)[1])(Graph()),
    }


if __name__ == "__main__":
    main()