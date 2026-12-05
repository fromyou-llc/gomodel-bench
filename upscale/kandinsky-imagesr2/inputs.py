"""Deterministic test inputs and workload definitions (output sizes match gomodel.ai sr2-rgb-* workloads).

Inputs are scikit-image's bundled public-domain photographs, resized with PIL Lanczos:
  square   = skimage.data.astronaut() (512x512)      -> 1024x1024
  portrait = skimage.data.coffee() (400x600) rotated 90 degrees counter-clockwise (600x400) -> 832x1216
"""
from __future__ import annotations

import numpy as np

WORKLOADS = {
    "2k-square":   {"input": "square",   "scale": 2, "in_w": 1024, "in_h": 1024, "out_w": 2048, "out_h": 2048, "gomodel_workload": "sr2-rgb-2k-square-c0"},
    "2k-portrait": {"input": "portrait", "scale": 2, "in_w": 832,  "in_h": 1216, "out_w": 1664, "out_h": 2432, "gomodel_workload": "sr2-rgb-2k-portrait-c0"},
    "4k-square":   {"input": "square",   "scale": 4, "in_w": 1024, "in_h": 1024, "out_w": 4096, "out_h": 4096, "gomodel_workload": "sr2-rgb-4k-square-c0"},
    "4k-portrait": {"input": "portrait", "scale": 4, "in_w": 832,  "in_h": 1216, "out_w": 3328, "out_h": 4864, "gomodel_workload": "sr2-rgb-4k-portrait-c0"},
}


def make_input(kind: str) -> np.ndarray:
    from PIL import Image
    from skimage import data
    if kind == "square":
        img = Image.fromarray(data.astronaut()).resize((1024, 1024), Image.LANCZOS)
    elif kind == "portrait":
        img = Image.fromarray(np.rot90(data.coffee())).resize((832, 1216), Image.LANCZOS)
    else:
        raise ValueError(kind)
    return np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))