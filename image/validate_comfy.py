#!/usr/bin/env python3
"""Check every run_comfy.py graph against a ComfyUI install's /object_info without a GPU (node names, required inputs,
file and option lists). usage: HF_HOME=... python validate_comfy.py [--comfy /opt/gmb/ComfyUI] [--port 8190]"""
import argparse, json, os, shutil, subprocess, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_comfy as R
import gmb_image as G

ap = argparse.ArgumentParser(); ap.add_argument("--comfy", default="/opt/gmb/ComfyUI"); ap.add_argument("--port", type=int, default=8190)
a = ap.parse_args()
repos = sorted({r for m in R.MODELS.values() for r in m["packs"]})
open(os.path.join(a.comfy, "extra_model_paths.yaml"), "w").write("".join(
    f"gmb{i}:\n  base_path: {R.snapshot(r)}\n  diffusion_models: diffusion_models\n  text_encoders: text_encoders\n  vae: vae\n" for i, r in enumerate(repos)))
shutil.copy(os.path.join(G.HERE, "comfy_gmb_nodes.py"), os.path.join(a.comfy, "custom_nodes", "gmb_nodes.py"))
env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
p = subprocess.Popen([sys.executable, "main.py", "--cpu", "--listen", "127.0.0.1", "--port", str(a.port), "--disable-auto-launch"],
                     cwd=a.comfy, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(240):
        try:
            oi = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{a.port}/object_info", timeout=30).read()); break
        except Exception:
            time.sleep(0.5)
finally:
    p.terminate(); p.wait(30)
bad = 0
for key, m in R.MODELS.items():
    g = R.Graph(); out = m["b"](g, "a cat", 1, 1024, "gmb_edit_source_1024.png"); g.add("GMBHostImage", images=out)
    errs = []
    for nid, n in g.nodes.items():
        spec = oi.get(n["class_type"])
        if not spec:
            errs.append(f"{nid} {n['class_type']}: unknown node"); continue
        req, opt = spec["input"].get("required", {}), spec["input"].get("optional", {})
        for k, v in req.items():
            if k not in n["inputs"] and not (v[0] == "COMFY_AUTOGROW_V3" and (any(i.startswith(k + ".") for i in n["inputs"]) or v[1].get("template", {}).get("min", 0) == 0)):
                errs.append(f"{nid} {n['class_type']}: missing required {k} = {json.dumps(v)[:300]}")
        for k, val in n["inputs"].items():
            s = req.get(k) or opt.get(k)
            if s is None:
                if "." not in k:
                    errs.append(f"{nid} {n['class_type']}: unknown input {k} (have {list(req) + list(opt)})")
                continue
            t = s[0]
            if isinstance(t, list) and not isinstance(val, list) and val not in t:
                errs.append(f"{nid} {n['class_type']}: {k}={val!r} not in {t[:20]}")
            if t == "COMBO" and not isinstance(val, list):
                opts = s[1].get("options", []) if len(s) > 1 else []
                if opts and val not in opts:
                    errs.append(f"{nid} {n['class_type']}: {k}={val!r} not in {opts[:20]}")
    bad += bool(errs)
    print(("OK   " if not errs else "FAIL ") + key)
    for e in errs:
        print("     " + e)
sys.exit(1 if bad else 0)