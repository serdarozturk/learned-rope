"""Packs workshop.py's baked light for the demo (run with the ml venv: numpy, Pillow): surface colour
times light, times SCALE, sRGB encoded, as WebP in public/workshop/. demo/workshop.ts divides by SCALE.
  ml/.venv/bin/python art/workshop/pack.py <folder with a_*.png and light_*.npy>
"""
import os
import sys

import numpy as np
from PIL import Image

from textures import srgb

SCALE = 3.0          # as in demo/workshop.ts
SIZE = {"floor": (3072, 1593), "wall": (3072, 706), "board": (1980, 1260), "clutter": (2048, 2048), "shell": (1024, 1024)}
src = sys.argv[1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "public", "workshop")


def linear(im):
    a = np.asarray(im.convert("RGB")).astype(np.float32) / 255
    return np.where(a < 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def resize(a, size, how):
    return np.stack([np.asarray(Image.fromarray(a[..., k].astype(np.float32), "F").resize(size, how)) for k in range(3)], -1)


for n, size in SIZE.items():
    a = np.load(os.path.join(src, f"light_{n}.npy")).astype(np.float32)
    if n in ("floor", "wall", "board"):
        # the bake's light is the diffuse light itself; smooth away what noise is left
        a = resize(resize(a, (a.shape[1] // 2, a.shape[0] // 2), Image.BOX), size, Image.BICUBIC)
        a = a * linear(Image.open(os.path.join(src, f"a_{n}.png")).resize(size, Image.LANCZOS))
    else:
        a = resize(a, size, Image.BOX)
    p = np.clip(a, 0, None) * SCALE
    print(f"{n:8s} mean {p.mean() / SCALE:.3f}, clipped {100 * (p.max(-1) > 1).mean():.2f} %", end="  ")
    f = os.path.join(out, n + ".webp")
    Image.fromarray((srgb(p) * 255 + 0.5).astype(np.uint8)).save(f, quality=86, method=5)
    print(f"{os.path.getsize(f) / 1e6:.2f} MB")
