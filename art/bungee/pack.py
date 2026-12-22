"""Packs valley.py's renders for the demo (run with the ml venv: numpy, Pillow):
the tree sprite atlas, the needle texture and the sky panorama as WebP in public/bungee/.
  ml/.venv/bin/python art/bungee/pack.py <folder with sprite_k.png, needles.png, sky.png>
"""
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

src = sys.argv[1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "public", "bungee")


def bleed(im, steps=6):
    """Colour under the transparent texels taken from their neighbours, so mip levels keep it."""
    a = np.asarray(im.convert("RGBA")).astype(float) / 255
    rgb, al = a[..., :3] * a[..., 3:], a[..., 3:]
    acc, w = rgb.copy(), al.copy()
    r = 2
    for _ in range(steps):
        pre = Image.fromarray((np.concatenate([rgb, al], -1) * 255).astype(np.uint8), "RGBA").filter(ImageFilter.BoxBlur(r))
        p = np.asarray(pre).astype(float) / 255
        miss = w[..., 0] < 0.02
        acc[miss], w[miss] = p[..., :3][miss], p[..., 3:][miss]
        r *= 2
    c = acc / np.maximum(w, 1e-3)
    c[w[..., 0] < 0.02] = c[w[..., 0] >= 0.02].mean(0)
    return Image.fromarray((np.concatenate([np.clip(c, 0, 1), al], -1) * 255).astype(np.uint8), "RGBA")


sp = [bleed(Image.open(os.path.join(src, f"sprite_{k}.png"))) for k in range(8)]
w, h = 256, 512
atlas = Image.new("RGBA", (8 * w, h))
for k, s in enumerate(sp):
    atlas.paste(s.resize((w, h), Image.LANCZOS), (k * w, 0))
atlas.save(os.path.join(out, "trees.webp"), quality=88, exact=True, method=6)
bleed(Image.open(os.path.join(src, "needles.png"))).save(os.path.join(out, "needles.webp"), quality=88, exact=True, method=6)

sky = Image.open(os.path.join(src, "sky.png")).convert("RGB")
W, H = sky.size
a = np.asarray(sky).astype(float)
# below the far land the render has sky again (the canyon is not in it): the canyon's mean colour,
# so that what the bridge and the jumper reflect and receive from below is ground
y = np.arange(H) / H
f = np.clip((y - 0.545) / 0.03, 0, 1)[:, None, None]
a = a * (1 - f) + np.array([112, 108, 88.0]) * f
Image.fromarray(a.astype(np.uint8)).save(os.path.join(out, "sky.webp"), quality=90, method=4)
Image.fromarray(a.astype(np.uint8)).resize((1024, 512), Image.LANCZOS).save(os.path.join(out, "env.webp"), quality=90)
for n in sorted(os.listdir(out)):
    print(f"{n:18s} {os.path.getsize(os.path.join(out, n)) / 1e6:6.2f} MB")
