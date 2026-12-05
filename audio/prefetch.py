#!/usr/bin/env python3
"""Download a Hugging Face repo at a pinned commit and point the cache's refs/main at that commit,
so engines that load "main" internally get exactly this revision when run with HF_HUB_OFFLINE=1.
Usage: prefetch.py REPO REVISION [--include PATTERN ...] [--exclude PATTERN ...] [--type model|dataset]"""
import argparse
from pathlib import Path
from huggingface_hub import snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("revision")
ap.add_argument("--include", nargs="*"); ap.add_argument("--exclude", nargs="*")
ap.add_argument("--type", default="model")
ap.add_argument("--local-dir", default=None, help="download into this folder instead of the cache (for engines that read a checkpoints dir)")
a = ap.parse_args()
p = snapshot_download(a.repo, revision=a.revision, allow_patterns=a.include, ignore_patterns=a.exclude, repo_type=a.type, max_workers=16, local_dir=a.local_dir)
if a.local_dir:
    print(p); raise SystemExit
ref = Path(HF_HUB_CACHE) / f"{a.type}s--{a.repo.replace('/', '--')}" / "refs" / "main"
ref.parent.mkdir(parents=True, exist_ok=True)
ref.write_text(a.revision)
print(p)