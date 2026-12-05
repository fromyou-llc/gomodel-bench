"""Build the fixed VSR input: Kandinsky VSR 2.0's own promo clip (pinned revision), 24 fps, Lanczos-downscaled to
640x352, first 121 frames, stored as raw uint8 RGB (121, 352, 640, 3) so every machine feeds identical pixels."""
import subprocess
import sys

import numpy as np
from huggingface_hub import hf_hub_download

out = sys.argv[1] if len(sys.argv) > 1 else "inputs/vsr_640x352_121f.npy"
src = hf_hub_download("kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers", "assets/promo.mp4",
                      revision="8e0e442f31ddb946d5249da15f4d4ab1eff3bbb4")
W, H, N = 640, 352, 121
raw = subprocess.run(
    ["ffmpeg", "-v", "error", "-i", src, "-vf", f"fps=24,scale={W}:{H}:flags=lanczos", "-frames:v", str(N),
     "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
arr = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
assert arr.shape[0] == N, arr.shape
np.save(out, arr)
print(out, arr.shape)