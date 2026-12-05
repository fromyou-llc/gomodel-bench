"""Shared adapter helpers."""
import os, random
import numpy as np


def seed_all(seed=0):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def to_np(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().float().cpu().numpy()
    except Exception:
        pass
    return np.asarray(x, dtype=np.float32)


def sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


class Base:
    def __init__(self, cfg, outdir):
        self.cfg, self.outdir = cfg, outdir
        self.rev = cfg.get("hf_revision")
    def close(self):
        pass