"""The bungee scene's jumper: a clothed figure from a signed distance field (smooth unions of
tapered capsules and ellipsoids per garment, meshed with surface nets), a full-body harness and
ankle cuffs, bound to a small armature; writes public/bungee/jumper.glb.

  blender --background --factory-startup --python jumper.py -- [preview] log=...
Modelled standing, arms out in a T, facing -y (Blender) = +z in glTF, feet at z = 0, 1.80 m tall
with the helmet. The demo poses the bones.
"""
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *   # noqa: E402,F403
import common as C     # noqa: E402

# joints (left side is +x)
J = dict(
    pelvis=(0, 0.005, 0.95), spine=(0, -0.002, 1.08), chest=(0, 0.012, 1.24), neck=(0, 0.022, 1.475), head=(0, 0.004, 1.565), top=(0, 0, 1.80),
    shoulder=(0.175, 0.022, 1.415), elbow=(0.455, 0.034, 1.405), wrist=(0.705, 0.018, 1.405), hand=(0.885, 0.010, 1.400),
    hip=(0.092, 0.005, 0.915), knee=(0.105, -0.008, 0.50), ankle=(0.112, 0.022, 0.092), toe=(0.128, -0.165, 0.025))
J = {k: np.array(v, float) for k, v in J.items()}
mir = lambda p, s: np.array([s * p[0], p[1], p[2]])


# --- distance fields ---------------------------------------------------------------------------
def capsule(P, a, b, ra, rb, flat=None):
    """Tapered capsule; flat = (axis, factor) squeezes the cross-section along an axis."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    Q = P
    if flat is not None:
        ax, f = np.array(flat[0], float), flat[1]
        c = (P - a) @ ax
        base = (b - a) @ ax
        t0 = np.clip(((P - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        off = c - t0 * base
        Q = P + (off * (1 / f - 1))[..., None] * ax
    ab = b - a
    t = np.clip(((Q - a) @ ab) / (ab @ ab), 0, 1)
    d = np.linalg.norm(Q - a - t[..., None] * ab, axis=-1)
    return d - (ra + (rb - ra) * t)


def ellipsoid(P, c, r, rot=0.0):
    q = P - np.asarray(c, float)
    if rot:
        cs, sn = math.cos(rot), math.sin(rot)
        q = np.stack([q[..., 0], cs * q[..., 1] + sn * q[..., 2], -sn * q[..., 1] + cs * q[..., 2]], -1)
    r = np.asarray(r, float)
    k0 = np.linalg.norm(q / r, axis=-1)
    k1 = np.linalg.norm(q / (r * r), axis=-1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-9)


def smin(ds, k):
    d = ds[0]
    for e in ds[1:]:
        h = np.clip(0.5 + 0.5 * (e - d) / k, 0, 1)
        d = e + (d - e) * h - k * h * (1 - h)
    return d


def folds(P, amp, scale, seed, squash=(1, 1, 1)):
    n = fbm(P * np.array(squash) / scale, 3, seed=seed, ridged=True)
    return -amp * n


def torso(P, g=0.0):
    return smin([
        ellipsoid(P, (0, 0.000, 1.31), (0.160 + g, 0.112 + g, 0.170 + g)),
        ellipsoid(P, (0.068, -0.035, 1.335), (0.095 + g, 0.072 + g, 0.085 + g)),
        ellipsoid(P, (-0.068, -0.035, 1.335), (0.095 + g, 0.072 + g, 0.085 + g)),
        ellipsoid(P, (0, 0.004, 1.12), (0.140 + g, 0.100 + g, 0.170 + g)),
        capsule(P, (-0.135, 0.022, 1.412), (0.135, 0.022, 1.412), 0.060 + g, 0.060 + g),
        capsule(P, (0, 0.03, 1.40), (0, 0.022, 1.49), 0.075 + g, 0.055 + g),
    ], 0.055)


def pelvis(P, g=0.0):
    return smin([
        ellipsoid(P, (0, 0.006, 0.965), (0.158 + g, 0.112 + g, 0.115 + g)),
        ellipsoid(P, (0.078, 0.050, 0.925), (0.088 + g, 0.082 + g, 0.092 + g)),
        ellipsoid(P, (-0.078, 0.050, 0.925), (0.088 + g, 0.082 + g, 0.092 + g)),
    ], 0.05)


def arm(P, s, g=0.0):
    sh, el, wr = (mir(J[k], s) for k in ("shoulder", "elbow", "wrist"))
    return smin([
        ellipsoid(P, sh + (0, 0, 0.002), (0.070 + g, 0.064 + g, 0.066 + g)),
        capsule(P, sh, el, 0.053 + g, 0.041 + g),
        ellipsoid(P, sh * 0.55 + el * 0.45 + (0, -0.012, 0.004), (0.085, 0.043 + g, 0.046 + g)),
        capsule(P, el, wr, 0.043 + g, 0.030 + g),
        ellipsoid(P, el * 0.72 + wr * 0.28, (0.075, 0.044 + g, 0.043 + g)),
    ], 0.03)


def leg(P, s, g=0.0):
    hp, kn, an = (mir(J[k], s) for k in ("hip", "knee", "ankle"))
    return smin([
        capsule(P, hp, kn, 0.086 + g, 0.056 + g),
        ellipsoid(P, hp * 0.62 + kn * 0.38 + (0, -0.014, 0), (0.078 + g, 0.082 + g, 0.17)),
        capsule(P, kn, an, 0.054 + g, 0.037 + g),
        ellipsoid(P, kn * 0.68 + an * 0.32 + (0, 0.020, 0), (0.054 + g, 0.058 + g, 0.125)),
    ], 0.04)


def f_jacket(P):
    d = smin([torso(P, 0.014), arm(P, 1, 0.012), arm(P, -1, 0.012)], 0.045)
    # hem and collar
    d = smin([d, capsule(P, (0, 0.004, 0.985), (0, 0.004, 1.02), 0.140, 0.142, flat=((0, 1, 0), 0.74))], 0.03)
    d = smin([d, capsule(P, (0, 0.026, 1.45), (0, 0.016, 1.505), 0.070, 0.064)], 0.02)
    body = np.exp(-((np.abs(P[..., 0]) - 0.0) / 0.30) ** 4)
    d = d + body * folds(P, 0.0055, 0.16, 5, (0.7, 1, 1.9)) + (1 - body) * folds(P, 0.0065, 0.10, 6, (2.0, 0.8, 0.8))
    lo = 0.965 - P[..., 2]                                     # cut at the hem, wrists and neck
    d = np.maximum(d, lo)
    d = np.maximum(d, np.abs(P[..., 0]) - 0.700)
    return np.maximum(d, P[..., 2] - 1.515)


def f_trousers(P):
    d = smin([pelvis(P, 0.012), leg(P, 1, 0.009), leg(P, -1, 0.009)], 0.022)
    d = d + folds(P, 0.0062, 0.13, 8, (0.8, 0.8, 1.9)) * smooth((0.93 - P[..., 2]) / 0.1)
    d = np.maximum(d, P[..., 2] - 1.035)
    return np.maximum(d, 0.125 - P[..., 2])


def f_skin(P):
    """Head and neck, forearm ends are hidden by the gloves."""
    h = J["head"]
    face = smin([
        ellipsoid(P, h + (0, 0.012, 0.080), (0.075, 0.094, 0.098)),
        ellipsoid(P, h + (0, -0.026, 0.012), (0.056, 0.060, 0.070)),       # jaw
        ellipsoid(P, h + (0, -0.066, -0.028), (0.025, 0.020, 0.018)),      # chin
        ellipsoid(P, h + (0.034, -0.058, 0.034), (0.026, 0.024, 0.024)),   # cheeks
        ellipsoid(P, h + (-0.034, -0.058, 0.034), (0.026, 0.024, 0.024)),
        capsule(P, h + (0.030, -0.073, 0.079), h + (-0.030, -0.073, 0.079), 0.013, 0.013),   # brow
    ], 0.028)
    nose = smin([capsule(P, h + (0, -0.080, 0.066), h + (0, -0.100, 0.034), 0.0065, 0.0105),
                 ellipsoid(P, h + (0.010, -0.090, 0.031), (0.009, 0.010, 0.008)),
                 ellipsoid(P, h + (-0.010, -0.090, 0.031), (0.009, 0.010, 0.008))], 0.010)
    d = smin([face, nose], 0.012)
    lips = smin([capsule(P, h + (0.017, -0.079, 0.005), h + (-0.017, -0.079, 0.005), 0.0052, 0.0052, flat=((0, 0, 1), 0.7)),
                 capsule(P, h + (0.014, -0.079, -0.006), h + (-0.014, -0.079, -0.006), 0.0060, 0.0060, flat=((0, 0, 1), 0.75))], 0.002)
    d = smin([d, lips], 0.008)
    for s in (1, -1):                                             # eye sockets, ears
        sock = ellipsoid(P, h + (s * 0.031, -0.094, 0.062), (0.019, 0.016, 0.012))
        d = -smin([-d, sock], 0.012)
        d = smin([d, ellipsoid(P, h + (s * 0.076, 0.012, 0.045), (0.010, 0.020, 0.031))], 0.008)
    neck = capsule(P, (0, 0.032, 1.42), (0, 0.014, 1.565), 0.057, 0.054)
    return np.maximum(smin([d, neck], 0.03), 1.44 - P[..., 2])


def f_goggles(P, frame=False):
    """Wrap-around sports glasses: a curved shield over the eyes, and its frame."""
    h = J["head"] + (0, 0.004, 0.060)
    q = P - h
    shell = np.abs(ellipsoid(P, h, (0.0845, 0.1065, 0.160)))
    top = 0.024 - 0.10 * np.maximum(q[..., 1] + 0.075, 0)
    bot = -0.021 + 0.16 * np.maximum(q[..., 1] + 0.085, 0) + 0.020 * np.exp(-(q[..., 0] / 0.0115) ** 2)
    edge = np.maximum(np.maximum(q[..., 2] - top, bot - q[..., 2]), q[..., 1] + 0.020)      # inside < 0
    if not frame:
        return np.maximum(shell - 0.0022, edge)
    rim = np.hypot(np.maximum(shell - 0.001, 0), np.abs(edge)) - 0.0034
    temple = np.maximum(np.maximum(shell - 0.0028, np.abs(q[..., 2] - 0.012) - 0.0055), np.maximum(-0.024 - q[..., 1], q[..., 1] - 0.030))
    return smin([rim, temple], 0.003)


def f_helmet(P):
    h = J["head"] + (0, 0.010, 0.088)
    d = ellipsoid(P, h, (0.096, 0.121, 0.112))
    inner = ellipsoid(P, h, (0.085, 0.109, 0.101))
    # the rim: lower at the back, a short peak in front
    y, z = P[..., 1] - h[1], P[..., 2] - h[2]
    rim = 0.004 - 0.22 * np.clip(y, -0.2, 0.2) - 1.6 * np.clip(y, 0, 1) ** 2
    d = np.maximum(d, rim - z)
    d = np.maximum(d, -inner)
    band = np.maximum(np.abs(ellipsoid(P, h, (0.0960, 0.1210, 0.1120))) - 0.0036, np.abs(rim + 0.004 - z) - 0.005)
    d = smin([d, band], 0.006)
    vents = np.full(P.shape[:-1], 1.0)
    for x in (-0.045, 0.0, 0.045):
        vents = np.minimum(vents, capsule(P, h + (x, -0.055, 0.115), h + (x, 0.060, 0.118), 0.0085, 0.0085, flat=((0, 0, 1), 3.0)))
    return -smin([-d, vents], 0.004)


def f_gloves(P):
    ds = []
    for s in (1, -1):
        wr, hd = mir(J["wrist"], s), mir(J["hand"], s)
        e = np.array([s, 0, 0.0])
        palm = ellipsoid(P, wr + e * 0.062 + (0, -0.004, -0.003), (0.056, 0.046, 0.021))
        parts = [palm, capsule(P, wr - e * 0.030, wr + e * 0.03, 0.036, 0.031, flat=((0, 0, 1), 0.88))]
        for i, (y, L, r) in enumerate(((-0.034, 0.076, 0.0108), (-0.012, 0.086, 0.0112), (0.011, 0.080, 0.0108), (0.032, 0.062, 0.0098))):
            b = wr + e * 0.100 + (0, y, -0.002)
            m = b + e * L * 0.5 + (0, y * 0.16, -0.004)
            t = b + e * L + (0, y * 0.26, -0.014)
            parts += [capsule(P, b - e * 0.02, m, r * 1.08, r), capsule(P, m, t, r, r * 0.86)]
        th0, th1, th2 = wr + e * 0.030 + (0, -0.030, -0.006), wr + e * 0.066 + (0, -0.066, -0.014), wr + e * 0.096 + (0, -0.080, -0.018)
        parts += [capsule(P, th0, th1, 0.0165, 0.0128), capsule(P, th1, th2, 0.0128, 0.0108)]
        ds.append(smin(parts, 0.009))
    return np.minimum(*ds)


def foot_frame(P, s):
    a = mir(J["ankle"], s)
    yaw = s * 0.09
    q = P - a
    c, n = math.cos(yaw), math.sin(yaw)
    return np.stack([c * q[..., 0] + n * q[..., 1], -n * q[..., 0] + c * q[..., 1], q[..., 2] + a[2]], -1)


def f_shoes(P):
    ds = []
    for s in (1, -1):
        Q = foot_frame(P, s)
        up = smin([
            capsule(Q, (0, 0.028, 0.052), (0.004, -0.120, 0.044), 0.039, 0.040, flat=((0, 0, 1), 0.92)),
            ellipsoid(Q, (0.004, -0.150, 0.040), (0.045, 0.060, 0.032)),
            ellipsoid(Q, (0, 0.040, 0.060), (0.036, 0.038, 0.050)),
            capsule(Q, (0, -0.040, 0.075), (0, 0.004, 0.128), 0.034, 0.041),
        ], 0.028)
        up = np.maximum(up, Q[..., 2] - 0.140)
        ds.append(np.maximum(up, 0.018 - Q[..., 2]))
    return np.minimum(*ds)


def f_soles(P):
    ds = []
    for s in (1, -1):
        Q = foot_frame(P, s)
        plan = smin([capsule(Q * (1, 1, 0), (0, 0.036, 0), (0.004, -0.150, 0), 0.040, 0.048)], 0.01)
        h = np.abs(Q[..., 2] - 0.015) - 0.012
        d = np.maximum(plan, h)
        ds.append(np.where((plan > -0.008) & (h > -0.008), np.hypot(np.maximum(plan + 0.008, 0), np.maximum(h + 0.008, 0)) - 0.008, d))
    return np.minimum(*ds)


# --- meshing -----------------------------------------------------------------------------------
def surface_nets(f, lo, hi, h):
    lo, hi = np.array(lo, float), np.array(hi, float)
    n = np.ceil((hi - lo) / h).astype(int) + 1
    ax = [lo[i] + h * np.arange(n[i]) for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    D = np.empty(n)
    for i in range(0, n[0], 24):
        D[i:i + 24] = f(G[i:i + 24])
    S = D < 0
    c = [S[i:n[0] - 1 + i, j:n[1] - 1 + j, k:n[2] - 1 + k] for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    cnt = sum(q.astype(int) for q in c)
    cells = np.argwhere((cnt > 0) & (cnt < 8))
    acc, w = np.zeros((len(cells), 3)), np.zeros(len(cells))
    cor = [np.array(q) for q in ((0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1))]
    for a in range(8):
        for b in range(a + 1, 8):
            if np.abs(cor[a] - cor[b]).sum() != 1:
                continue
            da, db = D[tuple((cells + cor[a]).T)], D[tuple((cells + cor[b]).T)]
            m = (da < 0) != (db < 0)
            t = np.where(m, da / np.where(m, da - db, 1), 0)
            acc += m[:, None] * (cor[a] + t[:, None] * (cor[b] - cor[a]))
            w += m
    V = lo + h * (cells + acc / w[:, None])
    idx = np.full(n, -1)
    idx[tuple(cells.T)] = np.arange(len(cells))
    F = []
    for d in range(3):
        u, v = (d + 1) % 3, (d + 2) % 3
        e = np.eye(3, dtype=int)
        s0 = [slice(1, n[k] - 1) for k in range(3)]
        s0[d] = slice(0, n[d] - 1)
        s1 = list(s0)
        s1[d] = slice(1, n[d])
        A, B = S[tuple(s0)], S[tuple(s1)]
        q = np.argwhere(A != B) + np.array([0 if k == d else 1 for k in range(3)])
        if not len(q):
            continue
        ins = S[tuple(q.T)]
        quad = np.stack([idx[tuple(q.T)], idx[tuple((q - e[u]).T)], idx[tuple((q - e[u] - e[v]).T)], idx[tuple((q - e[v]).T)]], 1)
        quad[~ins] = quad[~ins][:, ::-1]
        F.append(quad)
    F = np.concatenate(F)
    # project onto the surface (two Newton steps along the numerical gradient)
    for _ in range(2):
        g = np.stack([f(V + np.eye(3)[k] * 1e-4) - f(V - np.eye(3)[k] * 1e-4) for k in range(3)], -1) / 2e-4
        g2 = np.maximum((g * g).sum(-1), 0.25)
        step = np.clip(f(V) / g2, -0.35 * h, 0.35 * h)
        V = V - step[:, None] * g
    return V, F


# --- skin weights -------------------------------------------------------------------------------
BONES = {   # name: (head, tail, parent)
    "pelvis": ("pelvis", "spine", None), "spine": ("spine", "chest", "pelvis"), "chest": ("chest", "neck", "spine"),
    "neck": ("neck", "head", "chest"), "head": ("head", "top", "neck"),
}
for sd in ("L", "R"):
    BONES.update({
        f"upperarm.{sd}": ("shoulder", "elbow", "chest"), f"forearm.{sd}": ("elbow", "wrist", f"upperarm.{sd}"), f"hand.{sd}": ("wrist", "hand", f"forearm.{sd}"),
        f"thigh.{sd}": ("hip", "knee", "pelvis"), f"shin.{sd}": ("knee", "ankle", f"thigh.{sd}"), f"foot.{sd}": ("ankle", "toe", f"shin.{sd}")})


def weights(V):
    """Smooth hand-made weights: along the trunk by height, along the limbs by joint planes."""
    x, y, z = V.T
    W = {b: np.zeros(len(V)) for b in BONES}
    up = lambda v, c, w: smooth((v - (c - w)) / (2 * w))
    ax = np.abs(x)
    left = x >= 0
    arm_ = up(ax, 0.165 + 0.35 * np.clip(1.40 - z, 0, 0.2), 0.050) * up(z, 1.24, 0.06)
    leg_ = up(0.955 - z - 0.25 * (0.09 - np.minimum(ax, 0.09)), 0.02, 0.06)
    trunk = (1 - arm_) * (1 - leg_)
    p1, p2 = up(z, 1.08, 0.07), up(z, 1.24, 0.07)
    nk, hd = up(z, 1.495, 0.022), up(z, 1.56, 0.03)
    W["pelvis"] = trunk * (1 - p1)
    W["spine"] = trunk * p1 * (1 - p2)
    W["chest"] = trunk * p2 * (1 - nk)
    W["neck"] = trunk * nk * (1 - hd)
    W["head"] = trunk * nk * hd
    e, wr = up(ax, 0.455, 0.040), up(ax, 0.705, 0.020)
    k, an = up(0.50 - z, 0, 0.055), up(0.118 - z, 0, 0.022)
    for sd, m in (("L", left), ("R", ~left)):
        W[f"upperarm.{sd}"] = m * arm_ * (1 - e)
        W[f"forearm.{sd}"] = m * arm_ * e * (1 - wr)
        W[f"hand.{sd}"] = m * arm_ * wr
        W[f"thigh.{sd}"] = m * leg_ * (1 - k)
        W[f"shin.{sd}"] = m * leg_ * k * (1 - an)
        W[f"foot.{sd}"] = m * leg_ * an
    return W


# --- straps --------------------------------------------------------------------------------------
def on_surface(f, P, lift):
    P = np.array(P, float)
    for _ in range(12):
        g = np.stack([f(P + np.eye(3)[k] * 1e-3) - f(P - np.eye(3)[k] * 1e-3) for k in range(3)], -1) / 2e-3
        g /= np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-6)
        P = P - np.clip(f(P) - lift, -0.03, 0.03)[:, None] * g * 0.9
    return P, g


def ribbon(f, pts, width, lift=0.004, thick=0.003, n=60, closed=False):
    """A strap: a band laid on the surface of f along a coarse path."""
    P = np.array(pts, float)
    if closed:
        P = np.concatenate([P, P[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.linspace(0, s[-1], n)
    Q = np.stack([np.interp(t, s, P[:, k]) for k in range(3)], -1)
    for _ in range(6):                                   # smooth the coarse path
        R = Q.copy()
        R[1:-1] = 0.25 * Q[:-2] + 0.5 * Q[1:-1] + 0.25 * Q[2:]
        if closed:
            R[0] = R[-1] = 0.25 * Q[-2] + 0.5 * Q[0] + 0.25 * Q[1]
        Q = R
    Q, g = on_surface(f, Q, lift)
    for _ in range(3):
        R = Q.copy(); R[1:-1] = 0.25 * Q[:-2] + 0.5 * Q[1:-1] + 0.25 * Q[2:]
        Q = R
    T = np.gradient(Q, axis=0)
    if closed:
        T[0] = T[-1] = Q[1] - Q[-2]
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    B = np.cross(T, g); B /= np.linalg.norm(B, axis=1, keepdims=True)
    N = np.cross(B, T)
    N *= np.sign((N * g).sum(1, keepdims=True))
    V = np.stack([Q - B * width / 2, Q - B * width / 2 + N * thick, Q + B * width / 2 + N * thick, Q + B * width / 2], 1).reshape(-1, 3)
    F = [(4 * i + a, 4 * i + (a + 1) % 4, 4 * i + 4 + (a + 1) % 4, 4 * i + 4 + a) for i in range(n - 1) for a in range(4)]
    return V, F


def ring(y0, z0, x0, rx, ry, n=20):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([x0 + rx * np.cos(a), y0 + ry * np.sin(a), np.full(n, z0)], -1)


def straps():
    body = lambda P: np.minimum(f_jacket(P), f_trousers(P))
    out = []
    add = lambda *a, **k: out.append(ribbon(*a, **k))
    add(body, ring(0.004, 1.035, 0, 0.17, 0.13), 0.046, n=80, closed=True)                 # waist
    add(body, ring(0.0, 1.285, 0, 0.19, 0.14), 0.040, n=80, closed=True)                   # chest
    for s in (1, -1):
        add(body, [(s * 0.055, -0.14, 1.035), (s * 0.060, -0.15, 1.18), (s * 0.075, -0.15, 1.30), (s * 0.090, -0.10, 1.44), (s * 0.085, 0.02, 1.49),
                   (s * 0.070, 0.13, 1.42), (s * 0.035, 0.15, 1.30), (s * 0.045, 0.14, 1.16), (s * 0.060, 0.14, 1.035)], 0.040, n=90)
        c = mir(J["hip"], s)                                                               # leg loops
        a = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        loop = np.stack([c[0] + s * 0.012 + 0.115 * np.cos(a), 0.012 + 0.125 * np.sin(a), 0.845 + 0.055 * s * np.cos(a)], -1)
        add(lambda P, s=s: np.minimum(leg(P, s, 0.018), np.maximum(pelvis(P, 0.016), 0.012 - s * P[..., 0])), loop, 0.044, n=70, closed=True)
        add(body, [(s * 0.075, -0.15, 1.035), (s * 0.10, -0.14, 0.95), (s * 0.115, -0.13, 0.87)], 0.036, n=24)
        add(body, [(s * 0.070, 0.15, 1.035), (s * 0.090, 0.17, 0.94), (s * 0.095, 0.15, 0.85)], 0.036, n=24)
    chin = J["head"]
    for s in (1, -1):
        add(f_skin, [chin + (s * 0.080, -0.010, 0.09), chin + (s * 0.078, -0.030, 0.03), chin + (s * 0.050, -0.055, -0.035), chin + (s * 0.004, -0.060, -0.055)], 0.013, lift=0.002, thick=0.002, n=30)
    return out


def cuffs():
    """Padded ankle cuffs over the trousers, the straps round them, and the webbing that joins them."""
    pad, web = [], []
    for s in (1, -1):
        a = mir(J["ankle"], s)
        kn = mir(J["knee"], s)
        d = (kn - a) / np.linalg.norm(kn - a)
        n, m = 24, 7
        V, F = [], []
        prof = [(0.075, 0.050), (0.082, 0.064), (0.105, 0.069), (0.150, 0.070), (0.195, 0.072), (0.222, 0.068), (0.230, 0.054)]
        for h, r in prof:
            c = a + d * h
            for i in range(n):
                th = 2 * math.pi * i / n
                V.append(c + (r * math.cos(th), r * 1.04 * math.sin(th) + 0.004, 0))
        for i in range(m - 1):
            for j in range(n):
                F.append((i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j))
        pad.append((np.array(V), F))
        for h in (0.110, 0.186):
            c = a + d * h
            V, F = [], []
            for i in range(n):
                th = 2 * math.pi * i / n
                for z_, r in ((-0.013, 0.0725), (0.013, 0.0735)):
                    V.append(c + (r * math.cos(th), r * 1.04 * math.sin(th) + 0.004, z_))
                    V.append(c + ((r + 0.004) * math.cos(th), (r + 0.004) * 1.04 * math.sin(th) + 0.004, z_))
            for i in range(n):
                o, q = 4 * i, 4 * ((i + 1) % n)
                F += [(o, q, q + 1, o + 1), (o + 1, q + 1, q + 3, o + 3), (o + 3, q + 3, q + 2, o + 2)]
            web.append((np.array(V), F))
    return pad, web


def merge(parts):
    V, F, o = [], [], 0
    for v, f in parts:
        V.append(np.asarray(v)); F += [tuple(o + i for i in q) for q in f]; o += len(v)
    return np.concatenate(V), F


def material(name, col, rough, metal=0.0, coat=0.0, bump=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*col, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = 0.08
    m.use_backface_culling = False
    return m


def main():
    pos, kw = args()
    log = Log(kw.get("log", os.path.join(C.HERE, "jumper.log")))
    try:
        sc = reset()
        arm_d = bpy.data.armatures.new("rig")
        rig = bpy.data.objects.new("rig", arm_d)
        sc.collection.objects.link(rig)
        bpy.context.view_layer.objects.active = rig
        bpy.ops.object.mode_set(mode="EDIT")
        for nme, (h, t, par) in BONES.items():
            s = -1 if nme.endswith(".R") else 1
            b = arm_d.edit_bones.new(nme)
            b.head, b.tail = mir(J[h], s).tolist(), mir(J[t], s).tolist()
            if par:
                b.parent = arm_d.edit_bones[par]
        bpy.ops.object.mode_set(mode="OBJECT")

        garments = [   # name, field, box, cell, triangles kept, material
            ("jacket", f_jacket, ((-0.76, -0.22, 0.93), (0.76, 0.24, 1.56)), 0.0085, 15000, material("jacket", (0.62, 0.085, 0.022), 0.62)),
            ("trousers", f_trousers, ((-0.27, -0.20, 0.10), (0.27, 0.24, 1.07)), 0.0085, 11000, material("trousers", (0.028, 0.034, 0.046), 0.82)),
            ("skin", f_skin, ((-0.13, -0.16, 1.40), (0.13, 0.18, 1.80)), 0.0050, 7500, material("skin", (0.56, 0.31, 0.205), 0.52)),
            ("lens", f_goggles, ((-0.10, -0.12, 1.58), (0.10, 0.05, 1.67)), 0.0026, 2600, material("lens", (0.012, 0.014, 0.018), 0.06, coat=1.0)),
            ("frame", lambda P: f_goggles(P, True), ((-0.10, -0.12, 1.58), (0.10, 0.05, 1.67)), 0.0026, 3200, material("frame", (0.02, 0.02, 0.022), 0.4)),
            ("helmet", f_helmet, ((-0.13, -0.16, 1.55), (0.13, 0.19, 1.82)), 0.0050, 8000, material("helmet", (0.80, 0.80, 0.78), 0.28, coat=0.6)),
            ("gloves", f_gloves, ((-0.94, -0.13, 1.33), (0.94, 0.10, 1.47)), 0.0044, 9000, material("gloves", (0.030, 0.031, 0.034), 0.7)),
            ("shoes", f_shoes, ((-0.22, -0.25, 0.00), (0.22, 0.12, 0.16)), 0.0055, 5000, material("shoes", (0.115, 0.125, 0.14), 0.7)),
            ("soles", f_soles, ((-0.22, -0.25, -0.01), (0.22, 0.12, 0.05)), 0.0060, 2400, material("soles", (0.72, 0.71, 0.68), 0.75)),
        ]
        obs = []

        def bind(name, V, F, mat, tris=None):
            ob = mesh_object(name, V, F, None, mat)
            if tris:
                have = sum(len(q.vertices) - 2 for q in ob.data.polygons)
                if have > tris:
                    d = ob.modifiers.new("d", "DECIMATE"); d.ratio = tris / have
                    bpy.context.view_layer.objects.active = ob
                    bpy.ops.object.modifier_apply(modifier="d")
                    ob.data.polygons.foreach_set("use_smooth", np.ones(len(ob.data.polygons), dtype=bool))
            co = np.empty(3 * len(ob.data.vertices)); ob.data.vertices.foreach_get("co", co)
            for b, w in weights(co.reshape(-1, 3)).items():
                g = ob.vertex_groups.new(name=b)
                for i in np.nonzero(w > 0.004)[0]:
                    g.add([int(i)], float(w[i]), "REPLACE")
            ob.parent = rig
            ob.modifiers.new("rig", "ARMATURE").object = rig
            obs.append(ob)
            log(name, len(ob.data.vertices), "vertices", sum(len(q.vertices) - 2 for q in ob.data.polygons), "triangles")

        for name, f, (lo, hi), h, tris, mat in garments:
            bind(name, *surface_nets(f, lo, hi, h), mat, tris)
        bind("harness", *merge(straps()), material("harness", (0.012, 0.013, 0.016), 0.6))
        pad, web = cuffs()
        bind("cuffs", *merge(pad), material("cuffs", (0.035, 0.036, 0.040), 0.85))
        bind("cuffweb", *merge(web), material("cuffweb", (0.70, 0.52, 0.03), 0.6))
        for o in obs:                                  # webbing has edges
            if o.name in ("harness", "cuffweb"):
                o.data.polygons.foreach_set("use_smooth", np.zeros(len(o.data.polygons), dtype=bool))

        # occlusion into vertex colours (in the T pose, short range: folds, straps, chin, rim)
        w = bpy.data.worlds.new("W"); sc.world = w
        w.light_settings.distance = 0.16
        sc.cycles.samples = 64
        for o in obs:
            a = o.data.color_attributes.new("Color", "BYTE_COLOR", "POINT")
            o.data.color_attributes.active_color = a
            bpy.ops.object.select_all(action="DESELECT")
            o.select_set(True)
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.bake(type="AO", target="VERTEX_COLORS")
        log("occlusion")
        os.makedirs(C.OUT, exist_ok=True)
        bpy.ops.object.select_all(action="DESELECT")
        for o in obs + [rig]:
            o.select_set(True)
        path = os.path.join(C.OUT, "jumper.glb")
        bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_yup=True, export_vertex_color="ACTIVE",
                                  export_all_vertex_colors=False, export_texcoords=False, export_animations=False, export_skins=True)
        log("saved jumper.glb", f"{os.path.getsize(path) / 1e6:.2f} MB")

        if "preview" in pos:
            from mathutils import Euler
            sc.world = None
            add_sun_and_sky(sc, sun_strength=5.0, sky_strength=0.9)
            for m in bpy.data.materials:
                b = m.node_tree and m.node_tree.nodes.get("Principled BSDF")
                if b:
                    c = m.node_tree.nodes.new("ShaderNodeVertexColor"); c.layer_name = "Color"
                    x = m.node_tree.nodes.new("ShaderNodeMix"); x.data_type = "RGBA"; x.blend_type = "MULTIPLY"; x.inputs["Factor"].default_value = 1
                    x.inputs["A"].default_value = b.inputs["Base Color"].default_value
                    m.node_tree.links.new(c.outputs[0], x.inputs["B"]); m.node_tree.links.new(x.outputs["Result"], b.inputs["Base Color"])
            tmp = kw["tmp"]
            for i, (loc, tgt, f) in enumerate([((1.3, -3.2, 1.35), (0, 0, 0.93), 36), ((0.42, -0.78, 1.72), (0, 0, 1.62), 36), ((-1.7, 2.6, 1.5), (0, 0, 0.95), 38)]):
                camera(sc, loc, tgt, f)
                render(sc, os.path.join(tmp, f"jumper_{i}.png"), 720, 760, 48)
                log("render", i)
        log("DONE")
    except Exception:
        import traceback
        log(traceback.format_exc())
        log("FAILED")


main()
