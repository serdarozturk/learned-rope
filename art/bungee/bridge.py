"""The bungee scene's bridge: a steel deck arch with laced ribs, spandrel columns, plate girders,
railings, a road, and the jump platform. build() makes the objects (valley.py uses it for the
shadow in the canyon's baked light); run as a script it bakes ambient occlusion into vertex
colours and writes public/bungee/bridge.glb.

  blender --background --factory-startup --python bridge.py -- [preview] log=...
With `solids` it only writes demo/rope/bridgeSolids.json: the same beams as boxes, for the contacts.
Blender axes: x downstream (the way the jumper leaps), y along the bridge, z up.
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

HALF = 54.0                    # half length of the deck
X0, X1 = -10.6, -1.3           # deck edges
RIBS = (-9.4, -2.5)            # the two arch ribs
SPRING_Y, SPRING_Z, CROWN_Z = 40.5, 19.0, 45.4


class Parts:
    """Collects boxes and tubes per material into one mesh each."""
    def __init__(self):
        self.v, self.f, self.n = {}, {}, {}
        self.solid, self.record = [], True

    def box(self, mat, a, b, w, h, up):
        """Notes a beam as a solid; paint, gratings and pieces thinner than 3 cm are left out."""
        if self.record and mat not in ("paint", "grating", "tread") and min(w, h) >= 0.03:
            self.solid.append((np.array(a, float), np.array(b, float), w, h, np.array(up, float)))

    def add(self, mat, verts, faces):
        v = self.v.setdefault(mat, [])
        f = self.f.setdefault(mat, [])
        o = self.n.get(mat, 0)
        v.append(np.asarray(verts, dtype=float))
        f.extend(tuple(o + i for i in q) for q in faces)
        self.n[mat] = o + len(verts)

    def beam(self, mat, a, b, w, h, up=(0, 0, 1), seg=1):
        """Box from a to b, width w (sideways) and height h (along up)."""
        self.box(mat, a, b, w, h, up)
        a, b = np.array(a, float), np.array(b, float)
        d = b - a
        d /= np.linalg.norm(d)
        s = np.cross(d, up)
        if np.linalg.norm(s) < 1e-6:
            s = np.cross(d, (1, 0, 0))
        s /= np.linalg.norm(s)
        u = np.cross(s, d)
        V, F = [], []
        for i in range(seg + 1):
            c = a + (b - a) * i / seg
            for q, r in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                V.append(c + s * q * w / 2 + u * r * h / 2)
        for i in range(seg):
            for k in range(4):
                o = 4 * i
                F.append((o + k, o + (k + 1) % 4, o + 4 + (k + 1) % 4, o + 4 + k))
        F += [(3, 2, 1, 0), tuple(4 * seg + k for k in range(4))]
        self.add(mat, V, F)

    def ibeam(self, mat, a, b, w, h, t=0.03, up=(0, 0, 1), seg=1):
        """I section: two flanges and a web."""
        a, b = np.array(a, float), np.array(b, float)
        up = np.array(up, float)
        d = (b - a) / np.linalg.norm(b - a)
        u = up - d * np.dot(up, d)
        u /= np.linalg.norm(u)
        self.box(mat, a, b, w, h, u)
        rec, self.record = self.record, False
        for s in (-1, 1):
            o = u * s * (h - t) / 2
            self.beam(mat, a + o, b + o, w, t, u, seg)
        self.beam(mat, a, b, t, h - 2 * t, u, seg)
        self.record = rec

    def tube(self, mat, pts, r, k=8):
        P = np.array(pts, float)
        n = len(P)
        if n == 2:
            self.box(mat, P[0], P[1], 1.8 * r, 1.8 * r, (0, 0, 1))
        T = np.gradient(P, axis=0) if n > 2 else np.repeat((P[1] - P[0])[None], n, 0)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        # a side direction no part of the tube runs along (a ring in x-z needs y)
        ref = np.eye(3)[[2, 0, 1]][np.argmin(np.abs(T).max(0)[[2, 0, 1]].round(6))]
        V, F = [], []
        for i in range(n):
            s = np.cross(T[i], ref)
            s /= np.linalg.norm(s)
            u = np.cross(s, T[i])
            for j in range(k):
                a = 2 * math.pi * j / k
                V.append(P[i] + r * (math.cos(a) * s + math.sin(a) * u))
        for i in range(n - 1):
            for j in range(k):
                o = i * k
                F.append((o + j, o + (j + 1) % k, o + k + (j + 1) % k, o + k + j))
        F += [tuple(range(k))[::-1], tuple((n - 1) * k + j for j in range(k))]
        assert np.isfinite(V).all()
        self.add(mat, V, F)


def arch_z(y):
    return CROWN_Z - (CROWN_Z - SPRING_Z) * (y / SPRING_Y) ** 2


def geometry():
    p = Parts()
    # --- arch ribs: two chords, laced
    depth = lambda y: 1.5 + 1.1 * (abs(y) / SPRING_Y) ** 1.5
    ys = np.linspace(-SPRING_Y, SPRING_Y, 37)
    for x in RIBS:
        up = [np.array([x, y, arch_z(y)]) for y in ys]
        lo = [np.array([x, y * (1 - 0.0), arch_z(y) - depth(y)]) for y in ys]
        for q in (up, lo):
            for i in range(len(ys) - 1):
                p.ibeam("steel", q[i], q[i + 1], 0.50, 0.42, 0.045, seg=2)
        for i in range(len(ys)):
            p.ibeam("steel", up[i], lo[i], 0.30, 0.24, 0.03, up=(1, 0, 0))
            if i + 1 < len(ys):
                a, b = (up[i], lo[i + 1]) if (i % 2 == 0) == (ys[i] < 0) else (lo[i], up[i + 1])
                p.beam("steel", a, b, 0.16, 0.16)
                p.beam("steel", up[i] * 0.5 + lo[i] * 0.5 + (0.16, 0, 0), up[i] * 0.5 + lo[i] * 0.5 - (0.16, 0, 0), 0.7, 0.7, up=(0, 0, 1))
        # skewbacks
        for s in (-1, 1):
            y = s * SPRING_Y
            c = np.array([x, y + s * 1.7, SPRING_Z - 1.6])
            p.beam("concrete", c + (0, -s * 9.6, 9.6), c + (0, -s * 1.0, 0.0), 2.0, 3.9, seg=3)   # the rock face is at |y| 34
    # bracing between the ribs
    for i in range(0, len(ys) - 1):
        a, b = np.array([RIBS[0], ys[i], arch_z(ys[i])]), np.array([RIBS[1], ys[i], arch_z(ys[i])])
        p.beam("steel", a, b, 0.18, 0.20)
        d = depth(ys[i])
        p.beam("steel", a - (0, 0, d), b - (0, 0, d), 0.16, 0.18)
        if i % 2 == 0:
            c = np.array([RIBS[1], ys[i + 1], arch_z(ys[i + 1])])
            e = np.array([RIBS[0], ys[i + 1], arch_z(ys[i + 1])])
            p.beam("steel", a, c, 0.12, 0.12)
            p.beam("steel", b, e, 0.12, 0.12)
    # --- spandrel columns, cross-braced frames
    gz = 47.55                                   # underside of the girders
    cols = [y for y in ys[::3]]
    for y in cols:
        top, bot = gz, arch_z(y) + 0.2
        if top - bot < 0.5:
            for x in RIBS:
                p.beam("steel", (x, y, bot - 0.1), (x, y, top + 0.05), 0.5, 0.5)
            continue
        for x in RIBS:
            p.ibeam("steel", (x, y, bot), (x, y, top), 0.36, 0.36, 0.035, up=(0, 1, 0), seg=3)
        n = max(1, int(round((top - bot) / 6.0)))
        for k in range(n):
            za, zb = bot + (top - bot) * k / n, bot + (top - bot) * (k + 1) / n
            p.beam("steel", (RIBS[0], y, za), (RIBS[1], y, zb), 0.12, 0.12)
            p.beam("steel", (RIBS[1], y, za), (RIBS[0], y, zb), 0.12, 0.12)
            p.beam("steel", (RIBS[0], y, zb), (RIBS[1], y, zb), 0.16, 0.18)
    # --- deck: girders, floor beams, stringers, slab, kerbs, asphalt
    for x in RIBS:
        p.ibeam("steel", (x, -HALF, 48.3), (x, HALF, 48.3), 0.46, 1.5, 0.05, seg=40)
        for y in np.arange(-HALF + 1.5, HALF, 1.5):       # web stiffeners
            for s in (-1, 1):
                p.beam("steel", (x + s * 0.12, y, 47.62), (x + s * 0.12, y, 48.98), 0.02, 0.2, up=(1, 0, 0))
    for y in np.arange(-HALF + 1, HALF, 3.0):
        p.ibeam("steel", (X0 + 0.1, y, 48.95), (X1 - 0.1, y, 48.95), 0.26, 0.55, 0.03)
    for x in (-8.0, -6.0, -4.0):
        p.ibeam("steel", (x, -HALF, 49.1), (x, HALF, 49.1), 0.2, 0.36, 0.025, seg=20)
    p.beam("concrete", ((X0 + X1) / 2, -HALF, 49.42), ((X0 + X1) / 2, HALF, 49.42), X1 - X0, 0.30, seg=48)
    p.beam("asphalt", (-6.0, -HALF, 49.60), (-6.0, HALF, 49.60), 6.4, 0.07, seg=48)
    for x in (-9.9, -2.05):                               # walkways
        p.beam("concrete", (x, -HALF, 49.68), (x, HALF, 49.68), 1.3, 0.22, seg=48)
    for y in np.arange(-HALF + 2, HALF - 2, 6.0):         # centre line
        p.beam("paint", (-6.0, y, 49.638), (-6.0, y + 3.0, 49.638), 0.12, 0.008)
    for x in (-8.95, -3.05):
        p.beam("paint", (x, -HALF, 49.638), (x, HALF, 49.638), 0.10, 0.008, seg=20)
    # --- railings (open at the platform)
    gap = 1.75
    for x, spans in ((X0 + 0.12, [(-HALF, HALF)]), (X1 - 0.12, [(-HALF, -gap), (gap, HALF)])):
        for a, b in spans:
            n = int(round((b - a) / 2.0))
            for i in range(n + 1):
                y = a + (b - a) * i / n
                p.beam("rail", (x, y, 49.75), (x, y, 50.92), 0.07, 0.07)
            for z, r in ((50.95, 0.032), (49.92, 0.018)):
                p.tube("rail", [(x, a, z), (x, b, z)], r)
            m = int(round((b - a) / 0.14))
            for i in range(m + 1):
                y = a + (b - a) * i / m
                p.beam("rail", (x, y, 49.92), (x, y, 50.95), 0.016, 0.016)
    # --- jump platform: cantilever beams, grating, toe plate, side rails, anchor beam
    for y in (-1.55, 1.55):
        p.ibeam("orange", (-1.42, y, 49.62), (0.0, y, 49.62), 0.14, 0.30, 0.02)
        p.beam("steel", (-1.45, y, 48.25), (-0.12, y, 49.45), 0.08, 0.08)
        for x in (-1.35, -0.7, -0.06):
            p.tube("orange", [(x, y, 49.78), (x, y, 51.1)], 0.024)
        for z in (50.45, 51.1):
            p.tube("orange", [(-1.4, y, z), (-0.06, y, z)], 0.024)
    p.beam("orange", (-0.05, -1.62, 49.60), (-0.05, 1.62, 49.60), 0.10, 0.34)          # edge beam
    p.beam("steel", (-0.75, -1.5, 49.60), (-0.75, 1.5, 49.60), 0.08, 0.2)
    for y in np.arange(-1.46, 1.47, 0.045):               # grating bars
        p.beam("grating", (-1.36, y, 49.965), (-0.10, y, 49.965), 0.008, 0.05)
    for x in np.arange(-1.3, -0.08, 0.15):
        p.beam("grating", (x, -1.46, 49.972), (x, 1.46, 49.972), 0.008, 0.035)
    p.beam("tread", (-0.17, -0.55, 49.985), (-0.17, 0.55, 49.985), 0.34, 0.03)         # step the jumper stands on
    # the cord's anchor on the edge beam (demo: x 0.10, z -0.9 -> y +0.9 here)
    p.beam("steel", (0.0, 0.80, 49.60), (0.0, 1.00, 49.60), 0.06, 0.2)
    t = np.linspace(0, 2 * math.pi, 17)
    p.tube("steel", [(0.055 + 0.055 * math.cos(q), 0.9, 49.585 + 0.055 * math.sin(q)) for q in t], 0.011, 8)
    # --- abutments
    for s in (-1, 1):
        p.beam("concrete", (-5.95, s * 49.6, 47.4), (-5.95, s * 60.0, 47.4), 10.6, 3.6, seg=4)
        p.beam("concrete", (-5.95, s * 50.2, 41.5), (-5.95, s * 57.0, 41.5), 9.6, 9.0, seg=3)
        for x in (X0 - 0.2, X1 + 0.2):
            p.beam("concrete", (x, s * 53.0, 50.0), (x, s * 54.4, 50.0), 0.7, 2.6)
    return p


COLORS = {   # base colour, roughness, metalness
    "steel": ((0.145, 0.20, 0.185), 0.52, 0.0),        # grey-green bridge paint
    "concrete": ((0.42, 0.40, 0.365), 0.92, 0.0),
    "asphalt": ((0.055, 0.056, 0.060), 0.95, 0.0),
    "paint": ((0.72, 0.71, 0.66), 0.8, 0.0),
    "rail": ((0.30, 0.33, 0.33), 0.45, 0.3),
    "orange": ((0.75, 0.20, 0.025), 0.42, 0.0),
    "grating": ((0.42, 0.44, 0.45), 0.4, 0.7),
    "tread": ((0.10, 0.10, 0.105), 0.9, 0.0),
}


def write_solids(path, reach=16.0):
    """The beams within `reach` of the platform as boxes: a, b, width, height, up; three.js axes."""
    p = geometry()
    p.solid.append((np.array((-1.36, 0, 49.965)), np.array((-0.10, 0, 49.965)), 2.92, 0.05, np.array((0, 0, 1.0))))   # the grating as a slab
    out = []
    for a, b, w, h, up in p.solid:
        if min(a[1], b[1]) > reach or max(a[1], b[1]) < -reach:
            continue
        out.append([round(float(q), 4) for q in (a[0], a[2], -a[1], b[0], b[2], -b[1], w, h, up[0], up[2], -up[1])])
    with open(path, "w", encoding="utf-8") as f:
        f.write("[\n" + ",\n".join(json.dumps(q) for q in out) + "\n]\n")
    return len(out)


def build():
    p = geometry()
    obs = []
    for name, (col, rough, metal) in COLORS.items():
        m = bpy.data.materials.new("bridge_" + name)
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*col, 1)
        b.inputs["Roughness"].default_value = rough
        b.inputs["Metallic"].default_value = metal
        ob = mesh_object("bridge_" + name, np.concatenate(p.v[name]), p.f[name], None, m, smooth_shade=False)
        bpy.context.view_layer.objects.active = ob
        ob.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.normals_make_consistent(inside=False)
        bpy.ops.object.mode_set(mode="OBJECT")
        ob.select_set(False)
        obs.append(ob)
    return obs


def main():
    pos, kw = args()
    log = Log(kw.get("log", os.path.join(C.HERE, "bridge.log")))
    try:
        if "solids" in pos:
            log("solids", write_solids(os.path.join(C.HERE, "..", "..", "demo", "rope", "bridgeSolids.json")))
            log("DONE")
            return
        sc = reset()
        obs = build()
        tris = sum(len(q.vertices) - 2 for o in obs for q in o.data.polygons)
        log("bridge triangles", tris)
        # a ground plane, so that the undersides see a dark canyon rather than sky
        if "preview" in pos:
            add_sun_and_sky(sc)
            sc.view_settings.exposure = 0.0
            tmp = kw["tmp"]
            for i, (loc, tgt, f) in enumerate([((55, 38, 44), (-5, 0, 40), 46), ((6, -5, 53), (-1.5, 0.3, 50), 50)]):
                camera(sc, loc, tgt, f)
                render(sc, os.path.join(tmp, f"bridge_{i}.png"), 960, 600, 32)
                log("render", i)
        # ambient occlusion per face corner
        w = sc.world or bpy.data.worlds.new("W")
        sc.world = w
        w.light_settings.distance = 6.0
        sc.cycles.samples = 48
        for o in obs:
            a = o.data.color_attributes.new("Color", "BYTE_COLOR", "CORNER")
            o.data.color_attributes.active_color = a
            o.data.color_attributes.render_color_index = 0
            bpy.ops.object.select_all(action="DESELECT")
            o.select_set(True)
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.bake(type="AO", target="VERTEX_COLORS")
            c = np.empty(4 * len(a.data), dtype=np.float32)
            a.data.foreach_get("color", c)
            log(o.name, "AO mean", round(float(c.reshape(-1, 4)[:, 0].mean()), 3))
            # vertices sit in the joints, where the occlusion is total: keep part of it on the large
            # members, none on the thin ones
            k = {"bridge_steel": 0.5, "bridge_concrete": 0.55}.get(o.name, 0.0)
            c = c.reshape(-1, 4)
            c[:, :3] = 1 - k + k * c[:, :3]
            a.data.foreach_set("color", c.ravel())
        os.makedirs(C.OUT, exist_ok=True)
        bpy.ops.object.select_all(action="DESELECT")
        for o in obs:
            o.select_set(True)
        path = os.path.join(C.OUT, "bridge.glb")
        bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_yup=True,
                                  export_vertex_color="ACTIVE", export_all_vertex_colors=False, export_texcoords=False,
                                  export_animations=False)
        log("saved bridge.glb", f"{os.path.getsize(path) / 1e6:.2f} MB")
        log("DONE")
    except Exception:
        import traceback
        log(traceback.format_exc())
        log("FAILED")


if __name__ == "__main__":
    main()
