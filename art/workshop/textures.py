"""Paint and surface colours (albedo) of the workshop's large flat surfaces, drawn with numpy and
Pillow: the floor, the brick back wall and the measuring board behind the ropes. workshop.py
puts them in its scene and bakes the light on them, pack.py multiplies the two.

  ml/.venv/bin/python art/workshop/textures.py <tmp folder> [font.ttf]
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# the room, Blender axes (x along the back wall, y towards it, z up), metres; as in workshop.py
X0, X1, Y0, Y1, H = -12.0, 15.0, -9.0, 5.0, 6.2
BOARD = (-3.7, 2.9, 0.12, 4.32)          # x0, x1, z0, z1 of the measuring board
rng = np.random.default_rng(5)


def noise(w, h, cells, octaves=5, gain=0.55):
    """Smooth value noise, about -1..1; `cells` across the width."""
    out, a, tot = np.zeros((h, w), np.float32), 1.0, 0.0
    for o in range(octaves):
        cx = int(cells * 2 ** o)
        cy = max(2, int(cx * h / w))
        if cx > w:
            break
        g = Image.fromarray(rng.standard_normal((cy + 1, cx + 1)).astype(np.float32), "F")
        out += a * np.asarray(g.resize((w, h), Image.BICUBIC))
        tot += a * a
        a *= gain
    return out / np.sqrt(tot)


def srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a < 0.0031308, a * 12.92, 1.055 * np.maximum(a, 1e-7) ** (1 / 2.4) - 0.055)


def save(a, path):
    Image.fromarray((srgb(a) * 255 + 0.5).astype(np.uint8)).save(path)
    print(os.path.basename(path), a.shape[1], "x", a.shape[0], "mean", a.reshape(-1, 3).mean(0).round(3))


def mask(w, h, draw, blur=0.8):
    im = Image.new("L", (w, h), 0)
    draw(ImageDraw.Draw(im))
    return np.asarray(im.filter(ImageFilter.GaussianBlur(blur))).astype(np.float32)[..., None] / 255


def floor():
    W = 4096
    s = W / (X1 - X0)
    Hh = int(round((Y1 - Y0) * s))
    px = lambda x, y: ((x - X0) * s, (Y1 - y) * s)          # image row 0 is the back wall
    big, mid, fine = noise(W, Hh, 5), noise(W, Hh, 40, 6), noise(W, Hh, 900, 3, 0.8)
    base = np.array([0.235, 0.232, 0.222]) * (1 + 0.13 * big + 0.10 * mid + 0.07 * fine)[..., None]
    # old oil and tyre marks
    oil = np.clip(noise(W, Hh, 13, 5) - 1.7, 0, 1)[..., None]
    base = base * (1 - 0.6 * np.clip(oil * 1.6, 0, 1))
    # saw-cut joints of the slab
    def joints(d):
        for x in np.arange(X0, X1 + 1, 4.5):
            d.line([px(x, Y0), px(x, Y1)], fill=255, width=2)
        for y in np.arange(Y0, Y1 + 1, 4.6667):
            d.line([px(X0, y), px(X1, y)], fill=255, width=2)
    base = base * (1 - 0.72 * mask(W, Hh, joints, 0.7))
    wear = np.clip(0.93 - 0.55 * np.clip(mid + 0.5 * fine - 0.75, 0, 1.5), 0, 1)[..., None]
    # lane lines and the hazard border of the test area
    yellow, black = np.array([0.62, 0.40, 0.035]), np.array([0.045, 0.045, 0.047])
    def lanes(d):
        for y in (-3.05, 2.45):
            d.line([px(X0, y), px(X1, y)], fill=255, width=int(0.09 * s))
    base = base + (yellow - base) * mask(W, Hh, lanes) * wear * 0.92
    a, b, c, e = -3.4, 3.4, -1.75, 1.45
    # a dark rubber mat inside the border: white nylon and steel are lost on bare concrete
    rub = np.array([0.050, 0.054, 0.058]) * (1 + 0.10 * big + 0.12 * mid + 0.16 * fine)[..., None]
    base = base + (rub - base) * mask(W, Hh, lambda d: d.rectangle([*px(a, e), *px(b, c)], fill=255), 0.6)
    def seams(d):
        for x in np.arange(a + 1.36, b - 0.1, 1.36):
            d.line([px(x, c), px(x, e)], fill=255, width=2)
    base = base * (1 - 0.55 * mask(W, Hh, seams, 0.6))
    def ring(d):
        d.rectangle([*px(a, e), *px(b, c)], outline=255, width=int(0.13 * s))
    m = mask(W, Hh, ring)
    yy, xx = np.mgrid[0:Hh, 0:W].astype(np.float32) / s
    stripe = (np.clip(np.sin((xx + yy) * 2 * np.pi / 0.42) * 12, -1, 1) * 0.5 + 0.5)[..., None]
    base = base + ((yellow * stripe + black * (1 - stripe)) - base) * m * wear * 0.94
    return base


def wall():
    W = 4096
    s = W / (X1 - X0)
    Hh = int(round(H * s))
    bw, bh, mo = 0.24, 0.075, 0.010
    y, x = np.mgrid[0:Hh, 0:W].astype(np.float32) / s
    z = H - y
    row = np.floor(z / bh)
    u = x / bw + 0.5 * (row % 2)
    fx, fz = (u % 1) * bw, (z % bh)
    edge = np.minimum(np.minimum(fx, bw - fx), np.minimum(fz, bh - fz))
    mortar = np.clip(1 - (edge - mo * 0.35) / (mo * 0.5), 0, 1)
    ids = (np.floor(u) * 131 + row * 977).astype(np.int64) % 4099
    tone = rng.standard_normal(4099).astype(np.float32)[ids]
    big, mid = noise(W, Hh, 6), noise(W, Hh, 60, 5)
    light, dado = np.array([0.50, 0.485, 0.44]), np.array([0.060, 0.118, 0.115])
    k = np.clip((z - 1.6) * 60, 0, 1)[..., None]
    c = dado + (light - dado) * k
    c = c * (1 + 0.055 * tone + 0.07 * big + 0.06 * mid)[..., None]
    c *= (1 - 0.34 * mortar)[..., None]
    band = np.clip(1 - np.abs(z - 1.6) / 0.035 * 1.0, 0, 1)[..., None] > 0
    c = np.where(band, np.array([0.55, 0.36, 0.04]) * (1 - 0.3 * mortar)[..., None], c)
    # chipped paint shows brick; grime towards the floor
    chip = np.clip((noise(W, Hh, 90, 5) - 2.2) * 5, 0, 1)[..., None]
    c = c + (np.array([0.24, 0.095, 0.06]) - c) * chip * 0.8
    c *= (1 - 0.35 * np.exp(-z / 0.35))[..., None]
    return c


def board(font):
    x0, x1, z0, z1 = BOARD
    W = 2640
    s = W / (x1 - x0)
    Hh = int(round((z1 - z0) * s))
    c = np.full((Hh, W, 3), 0.0, np.float32) + np.array([0.066, 0.082, 0.088])     # dark enough for white and steel ropes, not for black ones to vanish
    c = c * (1 + 0.035 * noise(W, Hh, 5) + 0.02 * noise(W, Hh, 300, 3))[..., None]
    px = lambda x, z: ((x - x0) * s, (z1 - z) * s)
    def lines(step, w):
        def f(d):
            for i in range(int(np.ceil(x0 / step)), int(x1 / step) + 1):
                d.line([px(i * step, z0), px(i * step, z1)], fill=255, width=w)
            for i in range(int(np.ceil(z0 / step)), int(z1 / step) + 1):
                d.line([px(x0, i * step), px(x1, i * step)], fill=255, width=w)
        return f
    pale = np.array([0.40, 0.45, 0.45])
    for step, w, k in ((0.1, 1, 0.07), (0.5, 3, 0.09), (1.0, 4, 0.20)):
        c = c + (pale - c) * mask(W, Hh, lines(step, w), 0.6) * k
    # heights in metres, on both sides
    f = ImageFont.truetype(font, int(0.21 * s))
    def nums(d):
        for z in (1, 2, 3, 4):
            for x, an in ((x0 + 0.12, "ls"), (x1 - 0.12, "rs")):
                d.text((px(x, z)[0], px(x, z)[1] - 0.035 * s), f"{z} m", fill=255, font=f, anchor=an)
    c = c + (np.array([0.66, 0.46, 0.07]) - c) * mask(W, Hh, nums, 0.7) * 0.85
    return c


if __name__ == "__main__":
    out = sys.argv[1]
    font = sys.argv[2] if len(sys.argv) > 2 else "/mnt/c/Windows/Fonts/bahnschrift.ttf"
    save(floor(), os.path.join(out, "a_floor.png"))
    save(wall(), os.path.join(out, "a_wall.png"))
    save(board(font), os.path.join(out, "a_board.png"))
