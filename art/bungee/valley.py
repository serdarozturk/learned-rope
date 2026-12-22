"""The bungee scene's canyon: terrain with path-traced light baked into its texture, river strip,
conifers (one mesh, scattered positions), and the far landscape and sky as a panorama.

  blender --background --factory-startup --python valley.py -- preview log=...   # quick render
  ... -- bake log=...                                                             # all outputs
"""
import json
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *   # noqa: E402,F403
import common as C     # noqa: E402
import bridge          # noqa: E402

pos, kw = args()
stage = pos[0] if pos else "preview"
log = Log(kw.get("log", os.path.join(C.HERE, "valley.log")))
TMP = kw.get("tmp", os.path.dirname(kw.get("log", C.HERE)))
rng = np.random.default_rng(11)


# --- terrain -----------------------------------------------------------------------------------
def centre(x):
    """The river's centre line y(x): straight under the bridge, bending out of sight both ways."""
    x = np.asarray(x, dtype=float)
    return 95 * smooth((x - 45) / 230) + 190 * smooth((x - 240) / 260) - 80 * smooth((-x - 60) / 220) - 190 * smooth((-x - 220) / 240)


PROFILE = np.array([   # v, distance from the centre line, height
    [0.00, 0, -4.5], [0.05, 14, -4.0], [0.085, 19.0, -0.8], [0.12, 23, 1.2], [0.20, 31, 8.5], [0.24, 34, 13.0],
    [0.36, 38, 28.5], [0.41, 44, 31.5], [0.52, 48.5, 44.0], [0.58, 54, 48.8], [0.66, 68, 50.3], [0.76, 105, 53],
    [0.88, 200, 63], [1.00, 420, 92]])


def terrain_points(x, side, v):
    """Points of one side at river position x (nu,) and profile parameter v (nv,)."""
    X = np.repeat(x[:, None], len(v), 1)
    V = np.repeat(v[None, :], len(x), 0)
    s = 10.0 * side
    # the control points wander along the river
    quiet = 1 - 0.8 * np.exp(-((x + 5) / 16) ** 2)      # keep the abutments' ground in place
    d = np.zeros_like(X)
    h = np.zeros_like(X)
    for j in range(len(PROFILE)):
        vj, dj, hj = PROFILE[j]
        amp_d = 0.0 if j < 1 else [0, 1.5, 2.5, 3.5, 4.5, 5, 6, 7, 7.5, 7, 7, 10, 20, 30][j]
        amp_h = [0, 0.6, 0.3, 0.8, 2.5, 3.5, 6, 6, 3.5, 2.0, 2, 4, 12, 26][j]
        P = np.stack([x / 38.0, np.full_like(x, s + 0.35 * j), np.zeros_like(x)], -1)
        dd = dj + amp_d * quiet * fbm(P, 4, seed=3 + side)
        hh = hj + amp_h * quiet * fbm(P + 50, 4, seed=9 + side)
        # tent weight of control point j in v
        w = np.zeros_like(v)
        if j > 0:
            v0 = PROFILE[j - 1][0]
            m = (v >= v0) & (v <= vj)
            w[m] = (v[m] - v0) / (vj - v0)
        if j + 1 < len(PROFILE):
            v1 = PROFILE[j + 1][0]
            m = (v > vj) & (v <= v1)
            w[m] = 1 - (v[m] - vj) / (v1 - vj)
        if j == 0:
            w[v == vj] = 1
        d += dd[:, None] * w[None, :]
        h += hh[:, None] * w[None, :]
    P = np.stack([X, centre(X) + side * d, h], -1)
    return P, V


def normals(P):
    du = np.gradient(P, axis=0)
    dv = np.gradient(P, axis=1)
    n = np.cross(du, dv)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    n[n[..., 2] < 0] *= -1
    return n


def x_samples():
    # dense near the bridge and the jump, coarse far away
    t = np.linspace(-1, 1, 760)
    q = 95 * t + 360 * np.sign(t) * np.abs(t) ** 3.2
    return q + 25


def build_terrain():
    x = x_samples()
    v = np.interp(np.linspace(0, 1, 230), [0, 0.10, 0.80, 1], [0, 0.07, 0.68, 1])
    parts = []
    for side in (1, -1):
        P, V = terrain_points(x, side, v)
        n = normals(P)
        steep = smooth((0.86 - n[..., 2]) / 0.4)
        above = smooth((P[..., 2] + 1) / 3)
        far = smooth((V - 0.62) / 0.1)
        # rock: buttresses (large), ledges (strata, a warped function of the height), blocks (small)
        big = fbm(P / np.array([17.0, 17.0, 34.0]), 4, seed=21, ridged=True)
        warp = 9.0 * fbm(P / 46.0, 4, seed=31) + 0.10 * P[..., 0]      # tilted, folded strata
        st = (P[..., 2] + warp) / 5.2
        ledge = np.abs((st % 1.0) - 0.5) * 2
        ledge = (smooth((ledge - 0.25) / 0.45) - 0.5) * smooth(0.5 + 1.6 * fbm(P / 21.0, 3, seed=33))
        small = fbm(P / np.array([4.0, 4.0, 2.6]), 5, seed=41, ridged=True)
        crack = -np.maximum(0.16 - np.abs(fbm(P / np.array([11.0, 11.0, 60.0]), 4, seed=37)), 0) / 0.16     # gullies
        disp = steep * above * (4.6 * big + 1.1 * ledge + 1.3 * small + 2.2 * crack)
        disp += (1 - steep) * above * (0.5 * fbm(P / 6.0, 4, seed=51))
        disp *= 1 - 0.85 * np.exp(-((P[..., 0] + 5) / 11) ** 2) * smooth((P[..., 2] - 40) / 6)
        P = P + n * disp[..., None]
        P[..., 2] += far * 9.0 * fbm(P * np.array([1, 1, 0]) / 90.0, 4, seed=61) * smooth((np.abs(P[..., 0] + 5) + np.abs(P[..., 1]) * 0.35 - 30) / 60)
        # boulders on the shore
        shore = np.exp(-((V - 0.13) / 0.035) ** 2)
        P[..., 2] += shore * np.maximum(fbm(P / 2.6, 3, seed=71), 0) ** 1.4 * 3.2
        parts.append((P, V))
    # one sheet: side -1 reversed (rim to river), then side +1 (river to rim)
    A, B = parts[1][0][:, ::-1], parts[0][0]
    P = np.concatenate([A, B[:, 1:]], 1)
    P[:, A.shape[1] - 1] = 0.5 * (A[:, -1] + B[:, 0])
    return x, P


def uv_of(P):
    """u along the river and v across, each evenly in the sheet's own mean arc length, with the part
    near the jump given more of the texture."""
    nu, nv = P.shape[:2]
    lu = np.linalg.norm(np.diff(P[:, nv // 2], axis=0), axis=-1)
    fine_u = np.interp(P[1:, nv // 2, 0], [-120, -50, 90, 170], [0.35, 1, 1, 0.35])
    U = np.concatenate([[0], np.cumsum(lu * fine_u)])
    mid = P[(P[:, nv // 2, 0] > -60) & (P[:, nv // 2, 0] < 100)]
    lv = np.linalg.norm(np.diff(mid, axis=1), axis=-1).mean(0)
    h = np.abs(np.arange(nv - 1) - nv / 2) / (nv / 2)
    lv = lv * np.interp(h, [0, 0.12, 0.2, 0.72, 0.85, 1], [0.35, 0.5, 1, 1, 0.4, 0.15])
    W = np.concatenate([[0], np.cumsum(lv)])
    uv = np.empty((nu, nv, 2))
    uv[..., 0] = (U / U[-1])[:, None]
    uv[..., 1] = (W / W[-1])[None, :]
    log(f"texture density near the jump: {4096 / U[-1]:.1f} px/m along, {4096 / W[-1]:.1f} px/m across (at 4096)")
    return uv * 0.998 + 0.001


def nodes(mat):
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    return nt, nt.nodes, nt.links


def terrain_material():
    m = bpy.data.materials.new("terrain")
    nt, N, L = nodes(m)
    out = N.new("ShaderNodeOutputMaterial")
    bsdf = N.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.95
    bsdf.inputs["Specular IOR Level"].default_value = 0.1
    L.new(bsdf.outputs[0], out.inputs[0])
    geo = N.new("ShaderNodeNewGeometry")
    P = geo.outputs["Position"]
    sepP, sepN = N.new("ShaderNodeSeparateXYZ"), N.new("ShaderNodeSeparateXYZ")
    L.new(P, sepP.inputs[0])
    L.new(geo.outputs["Normal"], sepN.inputs[0])

    def noise(scale, detail=6, rough=0.6, sx=1, sy=1, sz=1, dist=0.0):
        mp = N.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (sx, sy, sz)
        L.new(P, mp.inputs[0])
        n = N.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = rough
        n.inputs["Distortion"].default_value = dist
        L.new(mp.outputs[0], n.inputs["Vector"])
        return n.outputs[0]

    def mathn(op, a, b=0.0, c=None, clamp=False):
        n = N.new("ShaderNodeMath")
        n.operation = op
        n.use_clamp = clamp
        for i, q in enumerate((a, b, c)):
            if q is None:
                continue
            if isinstance(q, (int, float)):
                n.inputs[i].default_value = q
            else:
                L.new(q, n.inputs[i])
        return n.outputs[0]

    def rng_(v, a, b):
        n = N.new("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        n.inputs["From Min"].default_value, n.inputs["From Max"].default_value = a, b
        L.new(v, n.inputs["Value"])
        return n.outputs[0]

    def ramp(v, stops):
        r = N.new("ShaderNodeValToRGB")
        L.new(v, r.inputs[0])
        cr = r.color_ramp
        cr.elements[0].position, cr.elements[0].color = stops[0][0], (*stops[0][1], 1)
        cr.elements[1].position, cr.elements[1].color = stops[-1][0], (*stops[-1][1], 1)
        for p, c in stops[1:-1]:
            cr.elements.new(p).color = (*c, 1)
        return r.outputs[0]

    def mix(f, a, b, mode="MIX"):
        n = N.new("ShaderNodeMix")
        n.data_type = "RGBA"
        n.blend_type = mode
        if isinstance(f, (int, float)):
            n.inputs["Factor"].default_value = f
        else:
            L.new(f, n.inputs["Factor"])
        for k, q in (("A", a), ("B", b)):
            if isinstance(q, tuple):
                n.inputs[k].default_value = (*q, 1)
            else:
                L.new(q, n.inputs[k])
        return n.outputs["Result"]

    z = sepP.outputs["Z"]
    # rock: sediment bands (height, warped), stains running down, fine grain
    band = mathn("ADD", mathn("MULTIPLY", z, 0.022), mathn("MULTIPLY", noise(0.05, 4), 0.35))
    bands = noise(1.0, 7, 0.7, 0.012, 0.012, 0.62, 0.4)
    rock = ramp(mathn("ADD", mathn("MULTIPLY", bands, 0.8), mathn("SUBTRACT", band, 0.45)),
                [(0.12, (0.085, 0.072, 0.062)), (0.36, (0.21, 0.165, 0.125)), (0.5, (0.33, 0.255, 0.185)),
                 (0.62, (0.24, 0.205, 0.17)), (0.8, (0.42, 0.35, 0.265)), (0.95, (0.30, 0.27, 0.235))])
    stains = rng_(noise(1.0, 5, 0.6, 0.35, 0.35, 0.03), 0.5, 0.72)
    rock = mix(mathn("MULTIPLY", stains, 0.55), rock, (0.075, 0.068, 0.062))
    rock = mix(0.65, rock, ramp(noise(0.9, 9, 0.68), [(0.28, (0.35, 0.35, 0.36)), (0.7, (1.25, 1.22, 1.18))]), "MULTIPLY")
    # grass and scrub on what is flat enough
    grass = ramp(noise(0.16, 8, 0.65), [(0.3, (0.030, 0.052, 0.016)), (0.5, (0.075, 0.105, 0.030)), (0.68, (0.17, 0.165, 0.058))])
    grass = mix(0.6, grass, ramp(noise(2.6, 6, 0.7), [(0.3, (0.45, 0.45, 0.45)), (0.7, (1.3, 1.3, 1.25))]), "MULTIPLY")
    flat = mathn("ADD", sepN.outputs["Z"], mathn("MULTIPLY", mathn("SUBTRACT", noise(0.45, 7, 0.7), 0.5), 0.75))
    col = mix(rng_(flat, 0.63, 0.80), rock, grass)
    # gravel and a wet, dark waterline
    gravel = mix(0.7, (0.24, 0.215, 0.185), ramp(noise(3.2, 7, 0.75), [(0.3, (0.4, 0.4, 0.4)), (0.7, (1.4, 1.4, 1.4))]), "MULTIPLY")
    zz = mathn("ADD", z, mathn("MULTIPLY", mathn("SUBTRACT", noise(0.3, 5), 0.5), 4.0))
    col = mix(rng_(zz, 3.4, 1.8), col, gravel)
    col = mix(rng_(z, 0.75, 0.25), col, mix(0.62, col, (0.02, 0.02, 0.018)))
    L.new(col, bsdf.inputs["Base Color"])
    # relief finer than the mesh
    bump = N.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.9
    bump.inputs["Distance"].default_value = 0.55
    height = mathn("ADD", mathn("MULTIPLY", noise(0.55, 12, 0.7, 1, 1, 1.8), 1.0), mathn("MULTIPLY", noise(1.0, 6, 0.6, 0.05, 0.05, 1.5), 0.8))
    L.new(height, bump.inputs["Height"])
    L.new(bump.outputs[0], bsdf.inputs["Normal"])
    return m


# --- conifers ----------------------------------------------------------------------------------
def needle_image(path, W=512, H=256):
    """A fir branch seen from above: a stem, side twigs, needles on them; alpha is coverage."""
    img = np.zeros((H, W, 4), dtype=np.float32)
    dep = np.zeros((H, W), dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    def line(x0, y0, x1, y1, w0, w1, col):
        dx, dy = x1 - x0, y1 - y0
        l2 = dx * dx + dy * dy + 1e-6
        r = int(max(w0, w1) + 2)
        i0, i1 = max(int(min(x0, x1)) - r, 0), min(int(max(x0, x1)) + r + 1, W)
        j0, j1 = max(int(min(y0, y1)) - r, 0), min(int(max(y0, y1)) + r + 1, H)
        if i0 >= i1 or j0 >= j1:
            return
        X, Y = xx[j0:j1, i0:i1], yy[j0:j1, i0:i1]
        t = np.clip(((X - x0) * dx + (Y - y0) * dy) / l2, 0, 1)
        dist = np.hypot(X - x0 - t * dx, Y - y0 - t * dy)
        a = np.clip(w0 + (w1 - w0) * t - dist + 0.5, 0, 1)
        q = img[j0:j1, i0:i1]
        q[..., :3] = q[..., :3] * (1 - a[..., None]) + np.array(col, dtype=np.float32) * a[..., None]
        q[..., 3] = np.maximum(q[..., 3], a)
        dep[j0:j1, i0:i1] = np.maximum(dep[j0:j1, i0:i1], a)

    def twig(x0, y0, ang, length, shade):
        n = int(length / 4)
        x1, y1 = x0 + math.cos(ang) * length, y0 + math.sin(ang) * length
        line(x0, y0, x1, y1, 1.6, 0.7, (0.10, 0.075, 0.045))
        for i in range(n):
            t = (i + rng.random()) / n
            px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            for s in (-1, 1):
                a = ang + s * (0.75 + 0.35 * rng.random())
                nl = (15 + 7 * rng.random()) * (1 - 0.45 * t)
                g = shade * (0.75 + 0.5 * rng.random())
                line(px, py, px + math.cos(a) * nl, py + math.sin(a) * nl, 1.35, 0.55, (0.115 * g, 0.205 * g, 0.070 * g))

    cy = H / 2
    line(0, cy, W - 14, cy, 3.4, 1.0, (0.10, 0.07, 0.04))
    for i in range(27):
        t = (i + 0.4) / 27
        px = 8 + t * (W - 40)
        for s in (-1, 1):
            twig(px, cy, s * (1.02 - 0.45 * t + 0.12 * rng.random()), (1 - t) ** 0.8 * 118 + 16, 0.8 + 0.6 * t + 0.25 * rng.random())
    # colour under the empty texels, so mip levels do not fade to black
    fill = np.array([0.10, 0.18, 0.062], dtype=np.float32)
    img[..., :3] = np.where(img[..., 3:4] > 0.02, img[..., :3], fill)
    im = bpy.data.images.new("needles", W, H, alpha=True, float_buffer=False)
    im.colorspace_settings.name = "sRGB"
    srgb = img.copy()
    srgb[..., :3] = np.where(img[..., :3] < 0.0031308, img[..., :3] * 12.92, 1.055 * np.maximum(img[..., :3], 1e-6) ** (1 / 2.4) - 0.055)
    im.pixels.foreach_set(srgb.ravel())
    im.filepath_raw = path
    im.file_format = "PNG"
    im.save()
    im.pack()
    return im


def conifer(img, height=11.0, seed=1):
    """Trunk and whorls of drooping branch cards; normals point out from the trunk (soft shading)."""
    r = np.random.default_rng(seed)
    V, F, UV, NR, CO = [], [], [], [], []
    TV, TF, TN = [], [], []
    for i, (z, rad) in enumerate(((-0.6, 0.17), (height * 0.5, 0.09), (height * 0.97, 0.012))):
        for a in range(6):
            th = a * math.pi / 3
            TV.append((rad * math.cos(th), rad * math.sin(th), z))
    for i in range(2):
        for a in range(6):
            b = (a + 1) % 6
            TF.append((6 * i + a, 6 * i + b, 6 * i + 6 + b, 6 * i + 6 + a))
    z = height * 0.13
    k = 0
    while z < height * 0.985:
        t = z / height
        L0 = 0.27 * height * (1 - t) ** 0.82 + 0.16
        n = 6 if t < 0.75 else 4
        for j in range(n):
            a = 2 * math.pi * (j / n) + k * 0.9 + r.normal(0, 0.16)
            L1 = L0 * (0.82 + 0.33 * r.random())
            up = 0.16 + 0.55 * t + r.normal(0, 0.07)          # steeper towards the top
            w = 0.27 * L1 + 0.10
            zz = z + r.normal(0, 0.10)
            e, s = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0])
            roll = r.normal(0, 0.35)
            s = s * math.cos(roll) + np.array([0, 0, 1]) * math.sin(roll)
            b0 = len(V)
            for q in range(3):
                f = q / 2
                c = e * (L1 * f) + np.array([0, 0, zz + L1 * (up * f - 0.62 * f * f)])
                for sg in (-1, 1):
                    p = c + s * sg * w - np.array([0, 0, 0.14 * w])
                    V.append(p)
                    UV.append((f, 0.5 + 0.5 * sg))
                    nn = np.array([p[0], p[1], 0.0]) / (np.hypot(p[0], p[1]) + 0.35) + np.array([0, 0, 0.75])
                    NR.append(nn / np.linalg.norm(nn))
                    CO.append((0.34 + 0.66 * f ** 0.8) * (0.72 + 0.28 * t))        # darker inside and below
            for q in range(2):
                o = b0 + 2 * q
                F.append((o, o + 1, o + 3, o + 2))
        z += (0.052 + 0.03 * (1 - t)) * height * (0.85 + 0.3 * r.random()) * 0.60
        k += 1
    mat = bpy.data.materials.new("needles")
    nt, N, L = nodes(mat)
    out = N.new("ShaderNodeOutputMaterial")
    b = N.new("ShaderNodeBsdfPrincipled")
    b.inputs["Roughness"].default_value = 0.85
    b.inputs["Specular IOR Level"].default_value = 0.15
    t = N.new("ShaderNodeTexImage")
    t.image = img
    L.new(t.outputs[0], b.inputs["Base Color"])
    L.new(t.outputs[1], b.inputs["Alpha"])
    L.new(b.outputs[0], out.inputs[0])
    ob = mesh_object("needles", V, F, UV, mat, colors=np.repeat(np.array(CO)[:, None], 3, 1))
    ob.data.normals_split_custom_set_from_vertices([tuple(n) for n in NR])
    bark = bpy.data.materials.new("bark")
    nt, N, L = nodes(bark)
    out = N.new("ShaderNodeOutputMaterial")
    b = N.new("ShaderNodeBsdfPrincipled")
    b.inputs["Base Color"].default_value = (0.09, 0.062, 0.042, 1)
    b.inputs["Roughness"].default_value = 0.95
    L.new(b.outputs[0], out.inputs[0])
    tr = mesh_object("trunk", TV, TF, [(0, 0)] * len(TV), bark, colors=np.full((len(TV), 3), 0.6))
    log(f"conifer: {2 * len(F) + 2 * len(TF)} triangles")
    return ob, tr


def scatter(x, P):
    """Tree positions (x, y, z, height scale, turn): on ground flat enough, in patches."""
    n = normals(P)
    nu, nv = P.shape[:2]
    # area of each cell, so that the density is per square metre
    a = np.linalg.norm(np.cross(P[1:, :-1] - P[:-1, :-1], P[:-1, 1:] - P[:-1, :-1]), axis=-1)
    c = 0.25 * (P[1:, :-1] + P[:-1, :-1] + P[1:, 1:] + P[:-1, 1:])
    nz = 0.25 * (n[1:, :-1] + n[:-1, :-1] + n[1:, 1:] + n[:-1, 1:])[..., 2]
    patch = fbm(c * np.array([1, 1, 0]) / 26.0, 4, seed=81)
    dist = np.hypot(c[..., 0] - 5, c[..., 1])
    d = smooth((nz - 0.60) / 0.2) * smooth((c[..., 2] - 2.6) / 3.0) * smooth((patch + 0.28) / 0.45)
    d *= np.where(c[..., 2] > 45, 0.075, 0.05) * np.interp(dist, [0, 90, 220, 480], [1.0, 1, 0.62, 0.36])
    # keep the road over the bridge and the ground next to it clear
    d *= 1 - np.exp(-(np.maximum(np.abs(c[..., 0] + 5) - 7, 0) / 3) ** 4) * (c[..., 2] > 38)
    lam = d * a
    count = rng.poisson(lam)
    out = []
    for i, j in zip(*np.nonzero(count)):
        for _ in range(min(count[i, j], 6)):
            u, w = rng.random(2)
            p = (P[i, j] * (1 - u) + P[i + 1, j] * u) * (1 - w) + (P[i, j + 1] * (1 - u) + P[i + 1, j + 1] * u) * w
            s = float(np.clip(rng.lognormal(-0.08, 0.32), 0.35, 1.75))
            if p[2] < 45:
                s *= 0.72
            if np.hypot(p[0] - 5, p[1]) < 45 and p[2] < 12:
                s *= 0.7
            out.append((p[0], p[1], p[2] - 0.1, s, float(rng.random() * 2 * np.pi)))
    return np.array(out)


def instance_trees(T, objs):
    """Real instances for the light: linked duplicates."""
    col = bpy.data.collections.new("trees")
    bpy.context.scene.collection.children.link(col)
    for x, y, z, s, a in T:
        for o in objs:
            q = bpy.data.objects.new("t", o.data)
            q.location = (x, y, z)
            q.scale = (s, s, s)
            q.rotation_euler = (0, 0, a)
            col.objects.link(q)
    return col


# --- river and far land -------------------------------------------------------------------------
def river_strip(x):
    xs = x[::3]
    ys = np.linspace(-1, 1, 25)
    c = centre(xs)
    V = np.stack([np.repeat(xs[:, None], 25, 1), c[:, None] + 27 * ys[None, :], np.zeros((len(xs), 25))], -1)
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(xs), np.diff(c)))])
    uv = np.stack([np.repeat(s[:, None], 25, 1), np.repeat(27 * ys[None, :], len(xs), 0)], -1)   # metres
    return V.reshape(-1, 3), grid_faces(len(xs), 25), uv.reshape(-1, 2)


def far_land():
    """Rings of hills and mountains around the near terrain, for the panorama only."""
    na, nr = 1400, 300
    a = np.linspace(-np.pi, np.pi, na) + 0.3
    r = 330 * (26 ** np.linspace(0, 1, nr))
    A, R = np.meshgrid(a, r, indexing="ij")
    X, Y = R * np.cos(A), R * np.sin(A)
    P = np.stack([X, Y, 0 * X], -1)
    k = smooth((R - 300) / 900)
    hills = fbm(P / 620.0, 7, seed=101) * 85 + 70
    mnt = np.maximum(fbm(P / 2600.0, 9, seed=111, ridged=True, gain=0.52) + 0.18, 0) ** 1.35
    side = 0.62 + 0.38 * fbm(np.stack([np.cos(A), np.sin(A), 0 * A], -1) * 1.4, 3, seed=121)
    Z = 45 + k * hills + smooth((R - 1700) / 4200) * mnt * 1500 * side
    Z = Z * smooth((R - 520) / 160) - 60 * (1 - smooth((R - 520) / 160))      # nothing inside the canyon itself
    # the river's valley opens towards both ends
    wrap = lambda a: np.abs((a + np.pi) % (2 * np.pi) - np.pi)
    ang = np.minimum(wrap(A - np.arctan2(285, 480)), wrap(A - np.pi - np.arctan2(270, 430)))
    Z -= 40 * np.exp(-(ang / 0.10) ** 2) * (1 - smooth((R - 600) / 1500))
    return np.stack([X, Y, Z], -1)


def far_material():
    m = bpy.data.materials.new("far")
    nt, N, L = nodes(m)
    out = N.new("ShaderNodeOutputMaterial")
    b = N.new("ShaderNodeBsdfPrincipled")
    b.inputs["Roughness"].default_value = 1.0
    b.inputs["Specular IOR Level"].default_value = 0.0
    geo = N.new("ShaderNodeNewGeometry")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Normal"], sep.inputs[0])
    sz = N.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Position"], sz.inputs[0])
    n1 = N.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 0.012
    n1.inputs["Detail"].default_value = 12
    n1.inputs["Roughness"].default_value = 0.72
    L.new(geo.outputs["Position"], n1.inputs["Vector"])
    forest = N.new("ShaderNodeValToRGB")
    L.new(n1.outputs[0], forest.inputs[0])
    e = forest.color_ramp.elements
    e[0].position, e[0].color = 0.35, (0.016, 0.034, 0.013, 1)
    e[1].position, e[1].color = 0.68, (0.085, 0.10, 0.035, 1)
    # bare rock where steep or high, snow patches on top
    def mr(v, a, c):
        q = N.new("ShaderNodeMapRange")
        q.interpolation_type = "SMOOTHSTEP"
        q.inputs["From Min"].default_value, q.inputs["From Max"].default_value = a, c
        L.new(v, q.inputs["Value"])
        return q.outputs[0]
    def mx(f, a, c):
        q = N.new("ShaderNodeMix")
        q.data_type = "RGBA"
        L.new(f, q.inputs["Factor"])
        for kk, val in (("A", a), ("B", c)):
            if isinstance(val, tuple):
                q.inputs[kk].default_value = (*val, 1)
            else:
                L.new(val, q.inputs[kk])
        return q.outputs["Result"]
    add = N.new("ShaderNodeMath")
    add.operation = "MULTIPLY_ADD"
    L.new(n1.outputs[0], add.inputs[0])
    add.inputs[1].default_value = 420.0
    L.new(sz.outputs["Z"], add.inputs[2])
    col = mx(mr(add.outputs[0], 620, 980), forest.outputs[0], (0.17, 0.155, 0.14))
    col = mx(mr(sep.outputs["Z"], 0.72, 0.55), col, (0.15, 0.135, 0.12))
    L.new(col, b.inputs["Base Color"])
    bump = N.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 26.0
    L.new(n1.outputs[0], bump.inputs["Height"])
    L.new(bump.outputs[0], b.inputs["Normal"])
    # aerial perspective: towards the horizon's colour with the distance from the camera
    cam = N.new("ShaderNodeCameraData")
    ex = N.new("ShaderNodeMath")
    ex.operation = "MULTIPLY"
    ex.inputs[1].default_value = -1 / 6500.0
    L.new(cam.outputs["View Distance"], ex.inputs[0])
    ee = N.new("ShaderNodeMath")
    ee.operation = "EXPONENT"
    L.new(ex.outputs[0], ee.inputs[0])
    em = N.new("ShaderNodeEmission")
    em.inputs[0].default_value = (0.50, 0.63, 0.79, 1)
    mixs = N.new("ShaderNodeMixShader")
    L.new(ee.outputs[0], mixs.inputs[0])
    L.new(em.outputs[0], mixs.inputs[1])
    L.new(b.outputs[0], mixs.inputs[2])
    L.new(mixs.outputs[0], out.inputs[0])
    return m


def simple_material(name, color, rough=0.5, metal=0.0):
    m = bpy.data.materials.new(name)
    nt, N, L = nodes(m)
    out = N.new("ShaderNodeOutputMaterial")
    b = N.new("ShaderNodeBsdfPrincipled")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    L.new(b.outputs[0], out.inputs[0])
    return m


def save_image(sc, img, path, scale=1.0, quality=88, fmt="JPEG"):
    """A float image, times `scale`, as sRGB (no view transform)."""
    n = img.size[0] * img.size[1]
    px = np.empty(4 * n, dtype=np.float32)
    img.pixels.foreach_get(px)
    log("  linear mean", px.reshape(-1, 4)[:, :3].mean(0).round(3), "99.5 %", np.percentile(px.reshape(-1, 4)[::7, :3], 99.5).round(2))
    c = np.clip(px.reshape(-1, 4) * scale, 0, 1)
    c[:, :3] = np.where(c[:, :3] < 0.0031308, c[:, :3] * 12.92, 1.055 * np.maximum(c[:, :3], 1e-7) ** (1 / 2.4) - 0.055)
    c[:, 3] = 1
    o = bpy.data.images.new("out", img.size[0], img.size[1], alpha=False)
    o.colorspace_settings.name = "sRGB"
    o.pixels.foreach_set(c.ravel())
    o.update()
    o.filepath_raw = path
    o.file_format = fmt
    o.save(filepath=path, quality=quality)
    log("saved", os.path.basename(path), f"{os.path.getsize(path) / 1e6:.2f} MB, clipped {100 * (c[:, :3].max(1) >= 1).mean():.2f} %")
    bpy.data.images.remove(o)


SCALE = 0.55      # stored colour = radiance * SCALE, sRGB encoded


class Bin:
    """Arrays in one binary file, described in valley.json."""
    def __init__(self):
        self.b, self.d = bytearray(), {}

    def add(self, name, a, item=1, **meta):
        a = np.ascontiguousarray(a)
        while len(self.b) % 4:
            self.b.append(0)
        self.d[name] = dict(type=a.dtype.name, offset=len(self.b), count=int(a.size), item=item, **meta)
        self.b += a.tobytes()

    def add16(self, name, a):
        """Positions quantised to 16 bits over their box."""
        a = np.asarray(a, dtype=float)
        lo, hi = a.min(0), a.max(0)
        self.add(name, np.round((a - lo) / (hi - lo) * 65535).astype(np.uint16), a.shape[1], min=lo.tolist(), size=(hi - lo).tolist())


yup = lambda a: np.stack([a[..., 0], a[..., 2], -a[..., 1]], -1)      # Blender axes to three's


def bake(sc, ob, W, H, samples, name):
    img = bpy.data.images.new(name, W, H, float_buffer=True, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    nt = ob.data.materials[0].node_tree
    n = nt.nodes.new("ShaderNodeTexImage")
    n.image = img
    for q in nt.nodes:
        q.select = False
    n.select = True          # (q is n is never true for bpy wrappers)
    nt.nodes.active = n      # selected and active, or the bake does nothing
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    sc.cycles.samples = samples
    b = sc.render.bake
    b.use_pass_direct = b.use_pass_indirect = b.use_pass_color = True
    b.margin = 6
    r = bpy.ops.object.bake(type="DIFFUSE")
    assert r == {"FINISHED"}, r
    return img


def tree_light(T, V, F, B):
    """Sun and sky visibility at each tree (terrain and bridge only)."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    bvh = BVHTree.FromPolygons(V.tolist(), F.tolist())
    bvb = [BVHTree.FromObject(o, bpy.context.evaluated_depsgraph_get()) for o in B]
    dirs = []
    for i in range(18):
        z = (i + 0.5) / 18
        a = i * 2.39996
        r = math.sqrt(1 - z * z)
        dirs.append(Vector((r * math.cos(a), r * math.sin(a), z)))
    sun = Vector(C.SUN_DIR.tolist())
    out = np.empty((len(T), 2))
    for k, (x, y, z, s, a) in enumerate(T):
        sv = 0
        for f in (0.3, 0.6, 0.9):
            p = Vector((x, y, z + 11 * s * f))
            hit = bvh.ray_cast(p, sun)[0] is not None or (abs(x + 5) < 60 and any(q.ray_cast(p, sun)[0] is not None for q in bvb))
            sv += not hit
        p = Vector((x, y, z + 11 * s * 0.6))
        vis = sum((bvh.ray_cast(p, d)[0] is None) * (0.3 + d.z) for d in dirs) / sum(0.3 + d.z for d in dirs)
        out[k] = sv / 3, vis
    return out


def bake_all(sc, x, P, terr, river, trees, tree_obs, T, farob, RV, RF, ruv):
    q = kw.get("quality", "full")
    size, spp = (4096, 128) if q == "full" else (1024, 16)
    B = Bin()
    vl = bpy.context.view_layer
    # the demo's terrain: decimated, same texture coordinates; it is also what the light is baked on
    d = terr.modifiers.new("dec", "DECIMATE")
    d.ratio = 0.25
    vl.objects.active = terr
    bpy.ops.object.modifier_apply(modifier="dec")
    me = terr.data
    me.calc_loop_triangles()
    nt = len(me.loop_triangles)
    tri = np.empty(3 * nt, dtype=np.int64); me.loop_triangles.foreach_get("vertices", tri)
    trl = np.empty(3 * nt, dtype=np.int64); me.loop_triangles.foreach_get("loops", trl)
    co = np.empty(3 * len(me.vertices)); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    luv = np.empty(2 * len(me.loops)); me.uv_layers[0].data.foreach_get("uv", luv); luv = luv.reshape(-1, 2)
    vuv = np.zeros((len(co), 2)); vuv[tri] = luv[trl]           # one sheet, no seams: per vertex
    log("terrain for the demo", nt, "triangles", len(co), "vertices")
    B.add16("terrainPos", yup(co)); B.add("terrainUv", np.round(np.clip(vuv, 0, 1) * 65535).astype(np.uint16), 2)
    B.add("terrainIdx", tri.astype(np.uint32))
    # trees
    L = tree_light(T, co, tri.reshape(-1, 3), [o for o in bpy.data.objects if o.name.startswith("bridge_") and o.name[7:] in ("concrete", "steel")])
    log("tree light: sun", L[:, 0].mean().round(2), "sky", L[:, 1].mean().round(2))
    B.add("trees", np.concatenate([yup(T[:, :3]), T[:, 3:5], L], 1).astype(np.float32), 7)
    for o, nm in zip(tree_obs, ("needles", "trunk")):
        m = o.data
        m.calc_loop_triangles()
        ix = np.array([t.vertices[:] for t in m.loop_triangles]).ravel()
        v = np.array([w.co[:] for w in m.vertices])
        B.add(nm + "Pos", yup(v).astype(np.float32), 3); B.add(nm + "Idx", ix.astype(np.uint16))
        if nm == "needles":
            nn = np.zeros((len(v), 3)); uu = np.zeros((len(v), 2))
            for lp, cn, uvd in zip(m.loops, m.corner_normals, m.uv_layers[0].data):
                nn[lp.vertex_index] = cn.vector[:]; uu[lp.vertex_index] = uvd.uv[:]
            cc = np.array([c.color[0] for c in m.color_attributes[0].data])
            B.add("needlesNrm", yup(nn).astype(np.float32), 3); B.add("needlesUv", uu.astype(np.float32), 2)
            B.add("needlesAo", cc.astype(np.float32))
    # river
    B.add("riverPos", yup(RV).astype(np.float32), 3); B.add("riverM", ruv.astype(np.float32), 2)
    B.add("riverIdx", np.concatenate([RF[:, [0, 1, 2]], RF[:, [0, 2, 3]]]).astype(np.uint32))
    with open(os.path.join(C.OUT, "valley.bin"), "wb") as f:
        f.write(bytes(B.b))
    with open(os.path.join(C.OUT, "valley.json"), "w") as f:
        json.dump(dict(scale=SCALE, sunDir=yup(C.SUN_DIR).tolist(), treeHeight=11.0, spriteViews=8, spriteWidth=7.6, spriteHeight=12.4, arrays=B.d), f)
    log("valley.bin", round(len(B.b) / 1e6, 2), "MB")

    farob.hide_render = True
    # light on the ground
    im = bake(sc, terr, size, size, spp, "ground")
    log("ground baked")
    save_image(sc, im, os.path.join(C.OUT, "ground.webp"), SCALE, 86, "WEBP")
    # light reaching the water: a white strip
    wm = simple_material("white", (1, 1, 1), 1.0)
    river.data.materials.clear(); river.data.materials.append(wm)
    lay = river.data.uv_layers[0].data
    u = np.empty(2 * len(lay)); lay.foreach_get("uv", u); u = u.reshape(-1, 2)
    smax = u[:, 0].max()
    u[:, 0] /= smax; u[:, 1] = u[:, 1] / 54 + 0.5
    lay.foreach_set("uv", u.ravel())
    im = bake(sc, river, 2048 if q == "full" else 512, 128, 64, "waterlight")
    save_image(sc, im, os.path.join(C.OUT, "waterlight.webp"), 0.25, 85, "WEBP")

    # --- renders, straight linear * SCALE in sRGB
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.exposure = math.log2(SCALE)
    sc.render.image_settings.file_format = "PNG"
    # sprites of one tree in 8 view directions; the sun stays, the camera goes round
    for o in bpy.data.objects:
        if o.type == "MESH":
            o.hide_render = o not in tree_obs
    bpy.data.batch_remove(list(trees.objects))
    sc.render.film_transparent = True
    cam = camera(sc, (0, 0, 0), (1, 0, 0))
    cam.data.type = "ORTHO"
    cam.data.sensor_fit = "AUTO"
    cam.data.ortho_scale = 12.4
    from mathutils import Vector
    for k in range(8):
        a = 2 * math.pi * k / 8
        dv = Vector((math.cos(a), math.sin(a), 0.12))
        cam.location = Vector((0, 0, 5.6)) + dv * 40
        cam.rotation_euler = (-dv).to_track_quat("-Z", "Y").to_euler()
        render(sc, os.path.join(TMP, f"sprite_{k}.png"), 314, 512, 48)
    log("sprites")
    # sky and far land from above the bridge
    sc.render.film_transparent = False
    farob.hide_render = False
    cam = camera(sc, (4, 0, 47), (104, 0, 47))
    cam.data.type = "PANO"
    cam.data.panorama_type = "EQUIRECTANGULAR"
    w = 8192 if q == "full" else 2048
    render(sc, os.path.join(TMP, "sky.png"), w, w // 2, 32 if q == "full" else 8)
    log("panorama")


def main():
    os.makedirs(C.OUT, exist_ok=True)
    sc = reset()
    x, P = build_terrain()
    nu, nv = P.shape[:2]
    log("terrain", P.shape, "triangles", 2 * (nu - 1) * (nv - 1))
    uv = uv_of(P)
    terr = mesh_object("terrain", P.reshape(-1, 3), grid_faces(nu, nv), uv.reshape(-1, 2), terrain_material())
    img = needle_image(os.path.join(TMP, "needles.png"))
    needles, trunk = conifer(img)
    T = scatter(x, P)
    log("trees", len(T))
    trees = instance_trees(T, (needles, trunk))
    needles.hide_render = trunk.hide_render = True
    V, F, ruv = river_strip(x)
    river = mesh_object("river", V, F, ruv, simple_material("water", (0.012, 0.05, 0.048), 0.08))
    add_sun_and_sky(sc)
    far = far_land()
    farob = mesh_object("far", far.reshape(-1, 3), grid_faces(*far.shape[:2]), None, far_material())
    # a stand-in deck, so that the bridge's shadow falls on the canyon (the real one is separate)
    bridge.build()
    if stage == "preview":
        for i, (loc, tgt, f) in enumerate([((44, -30, 33), (0, 4, 27), 46), ((7, -1.5, 52.5), (12, 1, 0), 60), ((-30, 25, 62), (60, 0, 20), 50)]):
            if "view" in kw and str(i) not in kw["view"]:
                continue
            camera(sc, loc, tgt, f)
            render(sc, os.path.join(TMP, f"valley_{i}.png"), 960, 600, int(kw.get("samples", 48)))
            log("render", i)
        log("DONE")
        return
    bake_all(sc, x, P, terr, river, trees, (needles, trunk), T, farob, V, F, ruv)
    log("DONE")


try:
    main()
except Exception:
    import traceback
    log(traceback.format_exc())
    log("FAILED")
