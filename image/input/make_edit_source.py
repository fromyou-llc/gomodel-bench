#!/usr/bin/env python3
"""Make the fixed 1024x1024 edit source: a pinned public photo, checked by sha256, resized and centre-cropped.

  python make_edit_source.py [out=input/edit_source_1024.png]
"""
import hashlib, io, sys, urllib.request, os
from PIL import Image

URL = ("https://huggingface.co/datasets/huggingface/documentation-images/resolve/"
       "05ef26afe80deeea0ab951901e11c5274fcaf677/diffusers/cat.png")
SHA256 = "b3596420d2f0bdf3122f04c89b550d7ff504045312b6b1e075a0c2841531543d"
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "edit_source_1024.png")
raw = urllib.request.urlopen(URL, timeout=60).read()
assert hashlib.sha256(raw).hexdigest() == SHA256, "source image changed"
im = Image.open(io.BytesIO(raw)).convert("RGB")
s = 1024 / min(im.size)
im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
l, t = (im.width - 1024) // 2, (im.height - 1024) // 2
im.crop((l, t, l + 1024, t + 1024)).save(out)
print(out)