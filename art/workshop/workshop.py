"""The laboratory scenes' workshop, run inside Blender (see README.md here).

  ... workshop.py -- props log=<file> tmp=<folder>          public/workshop/props.glb
  ... workshop.py -- room [quality=full] log=... tmp=...    room.glb, baked light (npy / PNG in tmp), env.hdr
  either with `preview`: a few path-traced pictures in tmp instead

Blender axes: x along the back wall, y towards it, z up; three.js (x, z, -y). The props are drawn
lit in real time and move; the room is static, its light is baked.
"""
import math
import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bungee"))
from common import args, Log, reset, mesh_object, camera, render      # noqa: E402
from bridge import Parts                                              # noqa: E402

OUT = os.path.normpath(os.path.join(HERE, "..", "..", "public", "workshop"))
X0, X1, Y0, Y1, H = -12.0, 15.0, -9.0, 5.0, 6.2         # as in textures.py
BOARD = (-3.7, 2.9, 0.12, 4.32)
BOARD_Y = 2.2
rng = np.random.default_rng(3)

# base colour, roughness, metalness, emission (W/m2, or 0)
MATS = {
    "yellow": ((0.72, 0.40, 0.018), 0.42, 0.0, 0),
    "orange": ((0.70, 0.17, 0.018), 0.38, 0.0, 0),
    "black": ((0.022, 0.023, 0.025), 0.55, 0.0, 0),
    "rubber": ((0.018, 0.018, 0.019), 0.88, 0.0, 0),
    "steel": ((0.44, 0.45, 0.46), 0.34, 1.0, 0),
    "worn": ((0.56, 0.55, 0.53), 0.24, 1.0, 0),
    "grey": ((0.115, 0.135, 0.15), 0.48, 0.0, 0),
    "iron": ((0.085, 0.098, 0.115), 0.50, 0.25, 0),
    "glass": ((0.012, 0.018, 0.022), 0.06, 0.0, 0),
    "deck": ((0.10, 0.10, 0.105), 0.6, 0.6, 0),
    "white": ((0.62, 0.61, 0.57), 0.5, 0.0, 0),
    "lampred": ((0.45, 0.012, 0.01), 0.25, 0.0, 0),
    "lampwhite": ((0.85, 0.85, 0.80), 0.15, 0.0, 0),
    "beacon": ((0.85, 0.30, 0.01), 0.15, 0.0, 0),
    # the room only
    "wood": ((0.36, 0.22, 0.115), 0.7, 0.0, 0),
    "crate": ((0.42, 0.28, 0.15), 0.8, 0.0, 0),
    "card": ((0.38, 0.27, 0.165), 0.85, 0.0, 0),
    "red": ((0.42, 0.028, 0.02), 0.4, 0.0, 0),
    "blue": ((0.022, 0.085, 0.24), 0.45, 0.0, 0),
    "green": ((0.05, 0.16, 0.10), 0.45, 0.0, 0),
    "roof": ((0.30, 0.31, 0.31), 0.6, 0.0, 0),
    "truss": ((0.13, 0.17, 0.175), 0.5, 0.0, 0),
    "wallpaint": ((0.46, 0.45, 0.41), 0.7, 0.0, 0),
    "dado": ((0.060, 0.118, 0.115), 0.6, 0.0, 0),
    "door": ((0.30, 0.34, 0.35), 0.5, 0.0, 0),
    "pvc": ((0.55, 0.56, 0.55), 0.5, 0.0, 0),
    "rope_w": ((0.62, 0.60, 0.53), 0.8, 0.0, 0),
    "rope_b": ((0.045, 0.075, 0.19), 0.8, 0.0, 0),
    "rope_o": ((0.62, 0.20, 0.03), 0.8, 0.0, 0),
    "rope_s": ((0.33, 0.33, 0.34), 0.45, 0.0, 0),
    "window": ((0.8, 0.8, 0.8), 0.5, 0.0, ((0.62, 0.80, 1.0), 5.0)),
    "lamp": ((0.8, 0.8, 0.8), 0.5, 0.0, ((1.0, 0.88, 0.70), 26.0)),
}


def material(name, dirt=False):
    key = ("d_" if dirt else "") + name
    if key in bpy.data.materials:
        return bpy.data.materials[key]
    col, rough, metal, em = MATS[name]
    m = bpy.data.materials.new(key)
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    b = N["Principled BSDF"]
    # the demo lights the props more than the room (REFLECT in workshop.ts), for the ropes' sake: darker paint
    k = 1.0 if dirt or metal > 0.5 or name.startswith("lamp") else 0.55
    b.inputs["Base Color"].default_value = (*(k * c for c in col), 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = 0.0 if dirt else metal      # baked: diffuse light only
    if em:
        b.inputs["Emission Color"].default_value = (*em[0], 1)
        b.inputs["Emission Strength"].default_value = em[1]
    elif dirt:                                                       # uneven tone, streaks downwards
        geo = N.new("ShaderNodeNewGeometry")
        mp = N.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1, 1, 0.35)
        L.new(geo.outputs["Position"], mp.inputs[0])
        nz = N.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 4.0
        nz.inputs["Detail"].default_value = 8.0
        nz.inputs["Roughness"].default_value = 0.65
        L.new(mp.outputs[0], nz.inputs["Vector"])
        mr = N.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 0.3, 0.7
        mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = 0.68, 1.22
        L.new(nz.outputs[0], mr.inputs["Value"])
        mx = N.new("ShaderNodeVectorMath")
        mx.operation = "SCALE"
        mx.inputs[0].default_value = col
        L.new(mr.outputs[0], mx.inputs["Scale"])
        L.new(mx.outputs[0], b.inputs["Base Color"])
    return m


class P(Parts):
    """Parts with a few more shapes."""
    def box3(self, mat, lo, hi):
        lo, hi = np.array(lo, float), np.array(hi, float)
        c = (lo + hi) / 2
        self.beam(mat, (lo[0], c[1], c[2]), (hi[0], c[1], c[2]), hi[1] - lo[1], hi[2] - lo[2])

    def cyl(self, mat, a, b, r, k=24, r2=None):
        self.lathe(mat, [(r, 0.0), (r if r2 is None else r2, 1.0)], a, b, k)

    def lathe(self, mat, prof, a, b, k=32, closed=False):
        """Profile of (radius, fraction along a -> b) turned about the axis a b."""
        a, b = np.array(a, float), np.array(b, float)
        d = b - a
        n = d / np.linalg.norm(d)
        s = np.cross(n, (0, 0, 1) if abs(n[2]) < 0.9 else (1, 0, 0))
        s /= np.linalg.norm(s)
        u = np.cross(n, s)
        V, F, m = [], [], len(prof)
        for r, t in prof:
            for j in range(k):
                q = 2 * math.pi * j / k
                V.append(a + d * t + r * (math.cos(q) * s + math.sin(q) * u))
        for i in range(m if closed else m - 1):
            for j in range(k):
                o, p = i * k, ((i + 1) % m) * k
                F.append((o + j, o + (j + 1) % k, p + (j + 1) % k, p + j))
        if not closed:
            F += [tuple(range(k))[::-1], tuple((m - 1) * k + j for j in range(k))]
        self.add(mat, V, F)

    def torus(self, mat, c, axis, R, r, k=28, q=10, arc=(0, 2 * math.pi)):
        n = np.array(axis, float)
        n /= np.linalg.norm(n)
        s = np.cross(n, (0, 0, 1) if abs(n[2]) < 0.9 else (1, 0, 0))
        s /= np.linalg.norm(s)
        u = np.cross(n, s)
        c = np.array(c, float)
        full = arc[1] - arc[0] > 6.28
        ts = np.linspace(arc[0], arc[1], k + 1)[:k if full else None]
        V, F, m = [], [], len(ts)
        for t in ts:
            e = math.cos(t) * s + math.sin(t) * u
            for j in range(q):
                a = 2 * math.pi * j / q
                V.append(c + e * (R + r * math.cos(a)) + n * r * math.sin(a))
        for i in range(m if full else m - 1):
            for j in range(q):
                o, p = i * q, ((i + 1) % m) * q
                F.append((o + j, p + j, p + (j + 1) % q, o + (j + 1) % q))
        if not full:
            F += [tuple(range(q)), tuple((m - 1) * q + j for j in range(q))[::-1]]
        self.add(mat, V, F)

    def prism(self, mat, prof, y0, y1):
        """Outline of (x, z) points, anticlockwise seen from -y, from y0 to y1."""
        n = len(prof)
        V = [(x, y0, z) for x, z in prof] + [(x, y1, z) for x, z in prof]
        F = [tuple(range(n)), tuple(range(n, 2 * n))[::-1]] + [(i, i + n, (i + 1) % n + n, (i + 1) % n) for i in range(n)]
        self.add(mat, V, F)

    def bolt(self, c, axis, r=0.012, h=0.010):
        c, n = np.array(c, float), np.array(axis, float)
        self.lathe("steel", [(r, 0), (r, 0.8), (r * 0.8, 1)], c, c + n * h, 6)

    def make(self, name, bevel=0.004, seg=2, dirt=False, angle=38, bevels={}):
        """One object, a material slot per material; edges bevelled and shaded smooth."""
        obs = []
        for mat in self.v:
            ob = mesh_object(f"{name}_{mat}", np.concatenate(self.v[mat]), self.f[mat], None, material(mat, dirt), smooth_shade=True)
            me = ob.data
            import bmesh
            bm = bmesh.new()
            bm.from_mesh(me)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(me)
            bm.free()
            w = bevels.get(mat, bevel)
            if w:
                md = ob.modifiers.new("b", "BEVEL")
                md.width, md.segments, md.limit_method = w, seg, "ANGLE"
                md.angle_limit = math.radians(angle)
                md.use_clamp_overlap = True
                md.harden_normals = True
                bpy.context.view_layer.objects.active = ob
                bpy.ops.object.modifier_apply(modifier="b")
            else:
                me.set_sharp_from_angle(angle=math.radians(angle))
            obs.append(ob)
        bpy.ops.object.select_all(action="DESELECT")
        for o in obs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = obs[0]
        if len(obs) > 1:
            bpy.ops.object.join()
        ob = bpy.context.view_layer.objects.active
        ob.name = ob.data.name = name
        return ob


# --- the moving / swapped props -------------------------------------------------------------------
BEAM_Z = 3.2            # demo: BEAM_Y, where the ropes are tied


def stripes(p, x, y0, y1, z0, z1, t=0.004, n=10, sgn=-1):
    """Yellow and black slanting stripes on a plate facing -x (sgn -1) or +x."""
    p.box3("yellow", (min(x, x + sgn * t), y0, z0), (max(x, x + sgn * t), y1, z1))
    w, h = (y1 - y0) / n, z1 - z0
    for i in range(n):
        a = y0 + i * w
        q = [(a, z0), (a + w / 2, z0), (min(a + w / 2 + h, y1), z1), (min(a + h, y1), z1)]
        if q[2][0] - q[3][0] < 1e-6:
            q = q[:3]
        X, Xb = x + sgn * (t + 0.001), x
        m = len(q)
        V = [(X, y, z) for y, z in q] + [(Xb, y, z) for y, z in q]
        p.add("black", V, [tuple(range(m)), tuple(range(m, 2 * m))[::-1]] + [(k, k + m, (k + 1) % m + m, (k + 1) % m) for k in range(m)])


def gantry():
    p = P()
    zb, L = BEAM_Z + 0.115, 2.45                       # underside of the beam; half its length
    h, w = 0.24, 0.15
    p.ibeam("yellow", (-L, 0, zb + h / 2), (L, 0, zb + h / 2), w, h, 0.016)
    for x in np.arange(-2.0, 2.01, 1.0):               # web stiffeners
        for s in (-1, 1):
            p.box3("yellow", (x - 0.005, s * 0.008 if s > 0 else -w / 2 + 0.004, zb + 0.014), (x + 0.005, w / 2 - 0.004 if s > 0 else -0.008, zb + h - 0.014))
    for s in (-1, 1):                                  # rubber end stops, legs
        p.cyl("rubber", (s * L, 0, zb + h / 2), (s * (L + 0.05), 0, zb + h / 2), 0.035)
        x = s * 2.2
        p.box3("grey", (x - 0.10, -0.13, zb - 0.022), (x + 0.10, 0.13, zb - 0.002))
        for t in (-1, 1):
            p.beam("grey", (x, t * 0.07, zb - 0.02), (x, t * 0.72, 0.17), 0.08, 0.08, up=(1, 0, 0))
            for k in (-1, 1):
                p.bolt((x + k * 0.07, t * 0.105, zb - 0.022), (0, 0, -1))
            # swivel castor, braked
            c = np.array((x, t * 0.72, 0))
            p.box3("steel", c + (-0.06, -0.06, 0.155), c + (0.06, 0.06, 0.170))
            for k in (-1, 1):
                p.box3("steel", c + (k * 0.034 - 0.004, -0.045, 0.055), c + (k * 0.034 + 0.004, 0.045, 0.158))
            p.lathe("rubber", [(0.055, 0), (0.073, 0.12), (0.075, 0.5), (0.073, 0.88), (0.055, 1)], c + (-0.024, 0, 0.075), c + (0.024, 0, 0.075), 28)
            p.cyl("steel", c + (-0.045, 0, 0.075), c + (0.045, 0, 0.075), 0.012, 12)
            p.beam("red", c + (0, t * 0.05, 0.10), c + (0, t * 0.12, 0.07), 0.05, 0.008)
        p.beam("grey", (x, -0.66, 0.36), (x, 0.66, 0.36), 0.06, 0.06)
        p.beam("grey", (x, -0.33, 1.75), (x, 0.33, 1.75), 0.05, 0.05)
        p.beam("grey", (x, 0, zb - 0.75), (x - s * 0.62, 0, zb - 0.01), 0.05, 0.05, up=(0, 1, 0))      # knee brace
        p.beam("grey", (x, -0.16, zb - 0.75), (x, 0.16, zb - 0.75), 0.05, 0.05)
    return p.make("gantry", 0.003)


def testrack():
    """Rack of the wall scene: four gantry beams, 0.7 m apart, under two cross girders on four columns.
    16 ropes on each beam, x = -2.4 .. 2.4 (demo/wall/scene.ts)."""
    p = P()
    zb = BEAM_Z + 0.115
    h, w, L, X, Y = 0.24, 0.15, 2.92, 2.78, 1.42
    top = zb + h
    for y in (-1.05, -0.35, 0.35, 1.05):
        p.ibeam("yellow", (-L, y, zb + h / 2), (L, y, zb + h / 2), w, h, 0.016)
        for s in (-1, 1):
            p.box3("yellow", (s * 2.62 - 0.005, y - w / 2 + 0.004, zb + 0.014), (s * 2.62 + 0.005, y + w / 2 - 0.004, zb + h - 0.014))
            p.box3("grey", (s * X - 0.08, y - 0.09, top), (s * X + 0.08, y + 0.09, top + 0.014))
            for k in (-1, 1):
                p.bolt((s * X + k * 0.055, y - 0.055, top), (0, 0, -1))
    for s in (-1, 1):
        p.ibeam("grey", (s * X, -Y - 0.08, top + 0.014 + 0.10), (s * X, Y + 0.08, top + 0.014 + 0.10), 0.14, 0.20, 0.014)
        for t in (-1, 1):
            c = np.array((s * X, t * Y, 0))
            p.box3("grey", c + (-0.055, -0.055, 0.016), c + (0.055, 0.055, top + 0.012))
            p.box3("grey", c + (-0.13, -0.13, 0), c + (0.13, 0.13, 0.018))
            for i in (-1, 1):
                for j in (-1, 1):
                    p.bolt(c + (i * 0.095, j * 0.095, 0.018), (0, 0, 1), 0.013, 0.014)
            p.beam("grey", c + (0, -t * 0.02, zb - 0.62), c + (0, -t * 0.62, zb + h - 0.0), 0.05, 0.05, up=(1, 0, 0))
            stripes(p, s * X + s * 0.055, t * Y - 0.05, t * Y + 0.05, 0.9, 1.5, 0.003, 2, s)
        p.beam("grey", (s * X, -Y, 0.32), (s * X, Y, 0.32), 0.05, 0.05)
        p.beam("grey", (s * X, -Y, 0.36), (s * X, Y, 1.75), 0.035, 0.035, up=(1, 0, 0))
        p.beam("grey", (s * X, -Y, 1.79), (s * X, Y, 1.79), 0.05, 0.05)
    return p.make("testrack", 0.003)


def clamp():
    """Beam clamp and bow shackle; the rope is tied at the origin (the shackle's bow)."""
    p = P()
    zb = 0.115
    for s in (-1, 1):
        p.box3("grey", (-0.04, s * 0.05 - 0.032, zb - 0.014), (0.04, s * 0.05 + 0.032, zb))
        p.box3("grey", (-0.04, s * 0.078 - 0.006, zb - 0.010), (0.04, s * 0.078 + 0.006, zb + 0.034))
        p.box3("grey", (-0.04, s * 0.066 - 0.018, zb + 0.018), (0.04, s * 0.066 + 0.018, zb + 0.032))
        p.box3("grey", (-0.012, s * 0.016 - 0.005, zb - 0.075), (0.012, s * 0.016 + 0.005, zb - 0.008))
    p.cyl("steel", (0, -0.10, zb - 0.045), (0, 0.10, zb - 0.045), 0.007, 12)
    p.torus("steel", (0, 0, 0.028), (1, 0, 0), 0.024, 0.0062, 26, 10)
    p.box3("steel", (-0.008, -0.010, 0.040), (0.008, 0.010, 0.066))
    return p.make("clamp", 0.0025)


def post():
    """Guyed stanchion with an eye at (0, 0, 1.6), the rope's end; the body stands at x < 0."""
    p = P()
    x = -0.085
    p.box3("grey", (x - 0.045, -0.045, 0.014), (x + 0.045, 0.045, 1.72))
    p.box3("yellow", (x - 0.048, -0.048, 1.72), (x + 0.048, 0.048, 1.735))
    p.box3("grey", (x - 0.62, -0.24, 0), (x + 0.10, 0.24, 0.014))
    p.beam("grey", (x - 0.04, 0, 1.25), (x - 0.56, 0, 0.02), 0.05, 0.05, up=(0, 1, 0))
    for s in (-1, 1):
        p.beam("grey", (x, s * 0.04, 0.42), (x, s * 0.20, 0.02), 0.012, 0.09, up=(1, 0, 0))
        for bx in (x - 0.56, x + 0.05):
            p.bolt((bx, s * 0.20, 0.014), (0, 0, 1), 0.016, 0.014)
    p.box3("steel", (x + 0.045, -0.035, 1.555), (x + 0.053, 0.035, 1.645))
    p.torus("steel", (-0.016, 0, 1.6), (0, 1, 0), 0.018, 0.006, 24, 10)
    for z in (0.5, 0.8, 1.1, 1.4):
        p.box3("yellow", (x - 0.0465, -0.0465, z), (x + 0.0465, 0.0465, z + 0.06))
    return p.make("post", 0.004)


def anchor():
    """The bar scene's tie post: the eye at (0, 0, 2.0), body at x < 0."""
    p = P()
    x = -0.085
    p.box3("grey", (x - 0.045, -0.045, 0.014), (x + 0.045, 0.045, 2.14))
    p.box3("yellow", (x - 0.048, -0.048, 2.14), (x + 0.048, 0.048, 2.155))
    p.box3("grey", (x - 0.62, -0.26, 0), (x + 0.10, 0.26, 0.014))
    p.beam("grey", (x - 0.04, 0, 1.55), (x - 0.56, 0, 0.02), 0.05, 0.05, up=(0, 1, 0))
    for s in (-1, 1):
        p.beam("grey", (x, s * 0.04, 0.46), (x, s * 0.22, 0.02), 0.012, 0.09, up=(1, 0, 0))
        for bx in (x - 0.56, x + 0.05):
            p.bolt((bx, s * 0.22, 0.014), (0, 0, 1), 0.016, 0.014)
    p.box3("steel", (x + 0.045, -0.035, 1.955), (x + 0.053, 0.035, 2.045))
    p.torus("steel", (-0.016, 0, 2.0), (0, 1, 0), 0.018, 0.006, 24, 10)
    return p.make("anchor", 0.004)


def barstand():
    """Two trestles that carry the bar (axis at x 0, z 2.4, along y; the bar is drawn by the demo)."""
    p = P()
    for s in (-1, 1):
        y = s * 0.68
        p.box3("grey", (-0.04, y - 0.04, 0.05), (0.04, y + 0.04, 2.33))
        p.box3("grey", (-0.55, y - 0.045, 0), (0.55, y + 0.045, 0.05))
        for t in (-1, 1):
            p.beam("grey", (t * 0.03, y, 1.25), (t * 0.48, y, 0.05), 0.05, 0.05, up=(0, 1, 0))
            p.box3("yellow", (t * 0.55 - 0.012, y - 0.047, -0.0), (t * 0.55 + 0.012, y + 0.047, 0.052))
        # split bearing block, for bars up to 6 cm
        p.box3("yellow", (-0.075, y - 0.05, 2.33), (0.075, y + 0.05, 2.352))
        p.box3("iron", (-0.062, y - 0.032, 2.352), (0.062, y + 0.032, 2.452))
        for t in (-1, 1):
            p.bolt((t * 0.045, y, 2.452), (0, 0, 1), 0.010, 0.016)
    return p.make("barstand", 0.004)


def bollard():
    """Radius 5 cm to z 1.2 (the contact cylinder), above it a flared head; the base is let into the floor."""
    p = P()
    p.lathe("worn", [(0.05, 0.0), (0.05, 1.0)], (0, 0, 0.0), (0, 0, 1.2), 56)
    prof = [(0.05, 1.2), (0.055, 1.215), (0.078, 1.232), (0.086, 1.246), (0.086, 1.262), (0.076, 1.278), (0.045, 1.290), (0.012, 1.294)]
    p.lathe("yellow", [(r, (z - 1.2) / 0.1) for r, z in prof], (0, 0, 1.2), (0, 0, 1.3), 56)
    p.lathe("iron", [(0.17, 0.0), (0.17, 0.7), (0.165, 1.0)], (0, 0, -0.012), (0, 0, 0.0015), 56)
    for i in range(8):
        a = 2 * math.pi * (i + 0.5) / 8
        p.lathe("steel", [(0.012, 0), (0.012, 1)], (0.135 * math.cos(a), 0.135 * math.sin(a), 0.0), (0.135 * math.cos(a), 0.135 * math.sin(a), 0.004), 6)
    return p.make("bollard", 0.0, angle=30)


def ring():
    """A ring bolt in the floor; the rope's end is tied at the origin."""
    p = P()
    p.lathe("iron", [(0.075, 0), (0.075, 0.6), (0.07, 1)], (-0.03, 0, -0.01), (-0.03, 0, 0.002), 40)
    for s in (-1, 1):
        p.lathe("steel", [(0.009, 0), (0.009, 1)], (-0.03, s * 0.052, 0), (-0.03, s * 0.052, 0.006), 6)
        p.box3("steel", (-0.042, s * 0.026 - 0.006, 0), (-0.018, s * 0.026 + 0.006, 0.030))
    p.cyl("steel", (-0.03, -0.034, 0.019), (-0.03, 0.034, 0.019), 0.006, 12)
    p.torus("steel", (0.0, 0, 0.012), (0.25, 0, 1), 0.030, 0.0055, 32, 10)
    return p.make("ring", 0.0015)


def weight():
    """A cast test weight in a 1 m cube (the contact box; the demo scales it): the knot is on its top."""
    p = P()
    h = 0.5
    # body with a waist: two caps and slightly smaller sides, so that it reads as a casting
    p.box3("iron", (-h, -h, -h), (h, h, -h + 0.13))
    p.box3("iron", (-h, -h, h - 0.13), (h, h, h))
    p.box3("iron", (-h + 0.035, -h + 0.035, -h + 0.1), (h - 0.035, h - 0.035, h - 0.1))
    for sx in (-1, 1):
        for sy in (-1, 1):
            p.box3("iron", (sx * (h - 0.07) - 0.07, sy * (h - 0.07) - 0.07, -h + 0.05), (sx * (h - 0.07) + 0.07, sy * (h - 0.07) + 0.07, h - 0.05))
    # yellow plates for the marking (the demo writes the mass on them)
    for s in (-1, 1):
        p.box3("yellow", (-0.30, s * (h - 0.030) - 0.012, -0.20), (0.30, s * (h - 0.030) + 0.012, 0.20))
        p.box3("yellow", (s * (h - 0.030) - 0.012, -0.30, -0.20), (s * (h - 0.030) + 0.012, 0.30, 0.20))
    # lifting eye
    p.lathe("steel", [(0.085, 0), (0.085, 0.6), (0.06, 1)], (0, 0, h - 0.002), (0, 0, h + 0.035), 28)
    p.torus("steel", (0, 0, h + 0.075), (0, 1, 0), 0.058, 0.019, 32, 12)
    return p.make("weight", 0.022, 3, bevels={"yellow": 0.008, "steel": 0.004})


def wheel_parts(p, c, s, r=0.42, w=0.36):
    """A wheel about the y axis at c; s: the outer side."""
    a, b = np.array(c, float) + (0, -w / 2, 0), np.array(c, float) + (0, w / 2, 0)
    prof = [(0.25, 0.10), (0.30, 0.03), (r - 0.05, 0.0), (r - 0.012, 0.07), (r, 0.16), (r, 0.84), (r - 0.012, 0.93), (r - 0.05, 1.0), (0.30, 0.97), (0.25, 0.90)]
    p.lathe("rubber", prof, a, b, 56, closed=True)
    for i in range(36):                                  # tread lugs
        q = 2 * math.pi * i / 36
        for k in (-1, 1):
            m = np.array(c, float) + (math.cos(q + k * 0.04) * (r - 0.002), k * w * 0.20, math.sin(q + k * 0.04) * (r - 0.002))
            t = np.array((-math.sin(q), 0, math.cos(q)))
            p.beam("rubber", m - t * 0.018, m + t * 0.018, w * 0.30, 0.018, up=(math.cos(q), 0, math.sin(q)))
    f = lambda t: 0.5 + s * (t - 0.5)
    p.lathe("yellow", [(0.255, f(0.12)), (0.255, f(0.90)), (0.235, f(0.92)), (0.215, f(0.80)), (0.12, f(0.70)), (0.10, f(0.74)), (0.10, f(0.90)), (0.085, f(0.93))], a, b, 48)
    for i in range(8):
        q = 2 * math.pi * i / 8
        o = np.array(c, float) + (0.155 * math.cos(q), s * w * 0.235, 0.155 * math.sin(q))
        p.lathe("steel", [(0.015, 0), (0.015, 1)], o - (0, s * 0.01, 0), o + (0, s * 0.022, 0), 6)


WHEELS = [(0.98, -1.17), (0.98, 1.17), (3.30, -1.17), (3.30, 1.17)]
WR = 0.42


def tug():
    """A heavy tow tractor, its three hitches at x = 0, z = 0.5, y = -0.8, 0, 0.8 (demo: HITCH_Y,
    COMPARE_DX); it drives towards +x."""
    p = P()
    W = 1.38
    def arch(xc, r=0.52, n=12):
        return [(xc + r * math.cos(a), WR + r * math.sin(a)) for a in np.linspace(math.pi - 0.2, 0.2, n)]
    # hull between the wheels, and the fenders with their arches
    p.prism("orange", [(0.10, 0.30), (4.05, 0.30), (4.28, 0.46), (4.28, 0.84), (4.12, 1.0), (1.62, 1.0), (1.5, 0.93), (0.10, 0.93)], -0.96, 0.96)
    for s in (-1, 1):
        y0, y1 = (0.94, W) if s > 0 else (-W, -0.94)
        side = [(0.10, 0.36)] + arch(0.98) + arch(3.30) + [(4.05, 0.36), (4.24, 0.48), (4.24, 0.84), (4.10, 0.99), (0.10, 0.99)]
        p.prism("orange", side, y0, y1)
        p.box3("black", (0.16, s * (W + 0.004) - 0.004, 0.70), (0.42, s * (W + 0.004) + 0.004, 0.86))
        p.box3("yellow", (1.62, s * (W + 0.003) - 0.003, 0.74), (2.66, s * (W + 0.003) + 0.003, 0.80))
        for xs in (1.75, 2.10):                          # steps
            p.box3("deck", (xs, s * (W - 0.05) - 0.07, 0.40), (xs + 0.28, s * (W - 0.05) + 0.07, 0.43))
    # rear beam with stripes, hitches, lamps
    p.box3("grey", (0.04, -1.40, 0.34), (0.12, 1.40, 0.68))
    stripes(p, 0.04, -1.40, 1.40, 0.575, 0.675, n=16)
    for y in (-0.8, 0.0, 0.8):
        p.box3("steel", (0.018, y - 0.075, 0.43), (0.042, y + 0.075, 0.57))
        for a in (-1, 1):
            for b in (-1, 1):
                p.bolt((0.018, y + a * 0.055, 0.5 + b * 0.05), (-1, 0, 0), 0.009, 0.008)
        p.torus("steel", (-0.004, y, 0.5), (0, 1, 0), 0.024, 0.0085, 26, 10)
    for y in (-1.24, 1.24):
        p.box3("lampred", (0.024, y - 0.09, 0.40), (0.044, y + 0.09, 0.47))
        p.box3("lampwhite", (0.024, y - 0.09, 0.485), (0.044, y - 0.01, 0.545))
    # deck plate with a tool box and a ballast slab
    p.box3("deck", (0.16, -1.30, 0.985), (2.34, 1.30, 1.002))
    p.box3("grey", (0.30, -0.85, 1.0), (1.05, 0.85, 1.20))
    for y in (-0.55, 0.0, 0.55):
        p.torus("steel", (0.68, y, 1.20), (1, 0, 0), 0.05, 0.009, 16, 8, (0, math.pi))
    p.box3("black", (1.35, 0.35, 1.0), (1.95, 1.05, 1.34))
    p.box3("steel", (1.62, 0.34, 1.16), (1.68, 0.352, 1.24))
    p.torus("rope_o", (1.62, -0.66, 1.05), (0, 0, 1), 0.23, 0.045, 32, 10)
    p.torus("rope_o", (1.62, -0.66, 1.12), (0, 0, 1), 0.21, 0.04, 32, 10)
    # cab: sills, pillars, roof, glass
    cw, zs, zr = 0.80, 1.34, 2.02
    p.prism("orange", [(2.42, 0.98), (4.02, 0.98), (3.98, 1.22), (3.90, zs), (2.42, zs)], -cw, cw)
    base = {"r": (2.46, 2.52), "f": (3.88, 3.56)}
    for s in (-1, 1):
        for a, b in base.values():
            p.beam("black", (a, s * (cw - 0.035), zs - 0.02), (b, s * (cw - 0.035), zr), 0.07, 0.07, up=(1, 0, 0))
        p.beam("black", (3.05, s * (cw - 0.035), zs - 0.02), (3.05, s * (cw - 0.035), zr), 0.05, 0.05, up=(1, 0, 0))
        y = s * (cw - 0.03)
        p.prism("glass", [(2.48, zs - 0.01), (3.87, zs - 0.01), (3.56, zr), (2.53, zr)], y - 0.008, y + 0.008)
        p.beam("black", (3.80, s * (cw + 0.02), 1.52), (3.86, s * (cw + 0.24), 1.56), 0.022, 0.022)      # mirrors
        p.box3("black", (3.83, s * (cw + 0.27) - 0.07, 1.50), (3.87, s * (cw + 0.27) + 0.07, 1.74))
    for x0, x1 in ((3.88, 3.56), (2.47, 2.525)):
        q = [(x0, -cw + 0.06, zs - 0.01), (x0, cw - 0.06, zs - 0.01), (x1, cw - 0.06, zr), (x1, -cw + 0.06, zr)]
        p.add("glass", q + [(a + 0.012, b, c) for a, b, c in q], [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)])
    p.prism("orange", [(2.40, zr), (3.64, zr), (3.60, zr + 0.075), (2.46, zr + 0.085)], -cw - 0.03, cw + 0.03)
    p.lathe("black", [(0.075, 0), (0.075, 1)], (2.72, 0.45, zr + 0.08), (2.72, 0.45, zr + 0.11), 28)
    p.lathe("beacon", [(0.062, 0), (0.062, 0.6), (0.050, 0.88), (0.02, 1)], (2.72, 0.45, zr + 0.11), (2.72, 0.45, zr + 0.24), 28)
    p.tube("black", [(2.60, -0.62, zr + 0.08), (2.60, -0.62, zr + 0.34)], 0.012, 8)
    # seat and wheel behind the glass
    p.box3("black", (2.72, -0.28, 1.30), (3.10, 0.28, 1.42))
    p.box3("black", (2.66, -0.26, 1.40), (2.76, 0.26, 1.84))
    p.torus("black", (3.42, 0.0, 1.50), (-0.5, 0, 1), 0.17, 0.014, 24, 8)
    # front: grille, bumper, headlamps
    p.box3("black", (4.275, -0.62, 0.56), (4.295, 0.62, 0.82))
    for z in np.arange(0.59, 0.81, 0.045):
        p.box3("grey", (4.285, -0.60, z), (4.305, 0.60, z + 0.018))
    p.box3("black", (4.20, -1.40, 0.28), (4.40, 1.40, 0.44))
    for y in (-0.92, 0.92):
        for k in (-0.10, 0.10):
            p.lathe("steel", [(0.080, 0), (0.080, 1)], (4.20, y + k * 1.0, 0.70), (4.285, y + k * 1.0, 0.70), 28)
            p.lathe("lampwhite", [(0.068, 0), (0.066, 0.7), (0.03, 1)], (4.28, y + k * 1.0, 0.70), (4.302, y + k * 1.0, 0.70), 28)
    p.tube("grey", [(2.30, 0.62, 1.0), (2.30, 0.62, 2.02), (2.27, 0.62, 2.12), (2.18, 0.62, 2.16)], 0.045, 16)   # exhaust
    ob = p.make("tug", 0.010, 2, bevels={"orange": 0.022, "glass": 0.0, "steel": 0.003, "yellow": 0.0, "black": 0.004, "rope_o": 0.0, "beacon": 0.0, "lampwhite": 0.0})
    out = [ob]
    for i, (x, y) in enumerate(WHEELS):
        q = P()
        wheel_parts(q, (0, 0, 0), 1 if y > 0 else -1)
        w = q.make(f"wheel_{i}", 0.0, angle=32)
        w.location = (x, y, WR)
        w.parent = ob
        out.append(w)
    return out


def props():
    obs = [gantry(), testrack(), clamp(), post(), anchor(), barstand(), bollard(), ring(), weight()]
    return obs + tug()


def export(obs, path, log):
    bpy.ops.object.select_all(action="DESELECT")
    for o in obs:
        o.select_set(True)
    os.makedirs(OUT, exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_yup=True,
                              export_texcoords=any(o.data.uv_layers for o in obs), export_vertex_color="NONE", export_animations=False)
    tris = sum(len(q.vertices) - 2 for o in obs for q in o.data.polygons)
    log("saved", os.path.basename(path), f"{os.path.getsize(path) / 1e6:.2f} MB,", tris, "triangles")


# --- the room -----------------------------------------------------------------------------------
def quad(name, a, b, c, d, mat):
    """a b c d anticlockwise from the front; uv 0..1 from a."""
    return mesh_object(name, [a, b, c, d], [(0, 1, 2, 3)], [(0, 0), (1, 0), (1, 1), (0, 1)], mat, smooth_shade=False)


def picture(name, path):
    """A material with an albedo picture (textures.py)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    t = N.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(path)
    L.new(t.outputs[0], N["Principled BSDF"].inputs["Base Color"])
    N["Principled BSDF"].inputs["Roughness"].default_value = 0.8
    return m


def shell():
    """Roof, trusses, front and end walls, crane, lamps, ducts: far from the ropes."""
    p = P()
    # end walls and the front wall as thin slabs outside the room
    for x, s in ((X0, -1), (X1, 1)):
        lo, hi = min(x, x + s * 0.1), max(x, x + s * 0.1)
        p.box3("dado", (lo, Y0, 0), (hi, Y1, 1.6))
        p.box3("yellow", (lo, Y0, 1.6), (hi, Y1, 1.65))
        p.box3("wallpaint", (lo, Y0, 1.65), (hi, Y1, H))
    p.box3("dado", (X0, Y0 - 0.1, 0), (X1, Y0, 1.6))
    p.box3("wallpaint", (X0, Y0 - 0.1, 1.6), (X1, Y0, H))
    p.box3("roof", (X0, Y0, H), (X1, Y1, H + 0.05))
    for y in np.arange(Y0 + 0.2, Y1, 0.4):                 # corrugation
        p.box3("roof", (X0, y - 0.09, H - 0.05), (X1, y + 0.09, H))
    # columns and trusses
    for x in np.arange(-12.0, 15.1, 4.5):
        x = min(max(x, X0 + 0.12), X1 - 0.12)
        for y in (Y0 + 0.13, Y1 - 0.13):
            p.ibeam("truss", (x, y, 0), (x, y, H - 0.1), 0.2, 0.24, 0.016, up=(0, 1, 0))
        zb, zt = H - 0.85, H - 0.12
        p.beam("truss", (x, Y0 + 0.2, zb), (x, Y1 - 0.2, zb), 0.12, 0.10)
        p.beam("truss", (x, Y0 + 0.2, zt), (x, Y1 - 0.2, zt), 0.12, 0.10)
        n = 14
        ys = np.linspace(Y0 + 0.3, Y1 - 0.3, n + 1)
        for i in range(n):
            a, b = (zb, zt) if i % 2 else (zt, zb)
            p.beam("truss", (x, ys[i], a), (x, ys[i + 1], b), 0.055, 0.055)
    # a bridge crane parked at the right: rails, girder, trolley, hook block
    for y in (Y0 + 0.42, Y1 - 0.42):
        p.ibeam("truss", (X0, y, 4.85), (X1, y, 4.85), 0.18, 0.30, 0.018)
    p.beam("yellow", (9.4, Y0 + 0.35, 5.12), (9.4, Y1 - 0.35, 5.12), 0.34, 0.42)
    p.beam("black", (9.4, Y0 + 0.2, 5.0), (9.4, Y0 + 0.7, 5.0), 1.5, 0.2)
    p.beam("black", (9.4, Y1 - 0.7, 5.0), (9.4, Y1 - 0.2, 5.0), 1.5, 0.2)
    p.box3("grey", (9.05, -0.2, 4.55), (9.75, 0.6, 4.92))
    p.cyl("yellow", (9.4, -0.25, 4.62), (9.4, 0.65, 4.62), 0.17)
    for y in (0.12, 0.28):
        p.tube("rope_s", [(9.4, y, 4.6), (9.4, y, 3.55)], 0.009, 6)
    p.box3("yellow", (9.32, 0.05, 3.25), (9.48, 0.35, 3.6))
    p.torus("steel", (9.4, 0.2, 3.06), (1, 0, 0), 0.10, 0.026, 24, 8, (-2.2, 2.4))
    # roller door in the right end wall, a window band in the left one and in the front wall
    p.box3("truss", (X1 - 0.10, -4.2, 0), (X1, -4.0, 4.3))
    p.box3("truss", (X1 - 0.10, 0.8, 0), (X1, 1.0, 4.3))
    p.box3("truss", (X1 - 0.35, -4.2, 4.0), (X1, 1.0, 4.45))
    for z in np.arange(0.0, 4.0, 0.10):
        p.beam("door", (X1 - 0.05, -4.0, z + 0.05), (X1 - 0.05, 0.8, z + 0.05), 0.03, 0.082)
    # ventilation duct with hangers
    prof = [(0.27, 0.0), (0.27, 1.0)]
    p.lathe("pvc", prof, (X0, 3.6, 5.0), (8.2, 3.6, 5.0), 28)
    for x in np.arange(X0 + 1, 8.0, 1.5):
        p.lathe("pvc", [(0.285, 0), (0.285, 1)], (x - 0.02, 3.6, 5.0), (x + 0.02, 3.6, 5.0), 28)
    for x in np.arange(-10.5, 8, 3.0):
        p.box3("door", (x - 0.16, 3.36, 4.70), (x + 0.16, 3.52, 4.82))
    # high-bay lamps
    for x in LAMPX:
        for y in LAMPY:
            p.tube("black", [(x, y, H - 0.1), (x, y, 5.62)], 0.008, 6)
            p.lathe("black", [(0.06, 1), (0.10, 0.75), (0.21, 0.12), (0.225, 0.0)], (x, y, 5.40), (x, y, 5.64), 28)
    return p.make("shell", 0.0, dirt=True)


LAMPX, LAMPY = (-9.75, -5.25, -0.75, 3.75, 8.25, 12.75), (-6.6, -1.2, 2.9)


def lights(sc):
    """Glowing windows and lamps (not exported: the demo shows them from the baked pictures)."""
    p = P()
    for x in LAMPX:
        for y in LAMPY:
            p.lathe("lamp", [(0.19, 0), (0.19, 1)], (x, y, 5.405), (x, y, 5.415), 28)
    ob = p.make("lamps", 0.0, dirt=True)
    # extra soft light on the test area, as from a rig above the camera
    for loc, tgt, size, e in (((2.6, -4.6, 5.3), (0, 0.2, 1.2), 1.6, 210), ((-4.2, -3.8, 5.3), (-0.6, 1.0, 1.4), 1.4, 90)):
        from mathutils import Vector
        d = bpy.data.lights.new("rig", "AREA")
        d.shape, d.size, d.energy, d.color = "DISK", size, e, (1.0, 0.93, 0.82)
        o = bpy.data.objects.new("rig", d)
        o.location = loc
        o.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(o)
    w = bpy.data.worlds.new("World")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.02, 0.022, 0.025, 1)
    return ob


def coil(p, mat, c, axis, R, r, n, layers=2):
    """A hung or lying coil of rope: slightly uneven turns."""
    ax = np.array(axis, float)
    for l in range(layers):
        for i in range(n):
            j = rng.normal(0, 0.012, 3)
            p.torus(mat, np.array(c) + ax * ((i - n / 2) * r * 1.9) + j, ax + rng.normal(0, 0.05, 3), R - l * r * 1.7 + rng.normal(0, 0.008), r, 32, 7)


def spool(p, mat, c, R, w, rr):
    """A wooden cable drum lying on its rim, axis along x."""
    c = np.array(c, float)
    for s in (-1, 1):
        a = c + (s * w / 2, 0, 0)
        p.lathe("crate", [(R, 0), (R, 1)], a - (0.02, 0, 0), a + (0.02, 0, 0), 40)
        p.lathe("steel", [(0.05, 0), (0.05, 1)], a - (0.03, 0, 0), a + (0.03, 0, 0), 20)
        for i in range(6):
            q = math.pi * i / 3
            p.lathe("steel", [(0.014, 0), (0.014, 1)], a + (s * 0.02, 0.45 * R * math.cos(q), 0.45 * R * math.sin(q)), a + (s * 0.032, 0.45 * R * math.cos(q), 0.45 * R * math.sin(q)), 6)
    p.lathe("crate", [(0.4 * R, 0), (0.4 * R, 1)], c - (w / 2, 0, 0), c + (w / 2, 0, 0), 30)
    n = int((w - 0.05) / (2 * rr))
    for i in range(n):
        x = c[0] + (i - (n - 1) / 2) * 2 * rr
        p.torus(mat, (x, c[1], c[2]), (1, 0.03, 0), R * 0.80 + rng.normal(0, 0.002), rr, 44, 7)


def rack(p, x0, x1, y0, y1, levels, h):
    for x in (x0, (x0 + x1) / 2, x1):
        for y in (y0, y1):
            p.box3("blue", (x - 0.045, y - 0.04, 0), (x + 0.045, y + 0.04, h))
        for z in np.arange(0.3, h - 0.3, 0.6):
            p.beam("blue", (x, y0, z), (x, y1, z + 0.5), 0.03, 0.03)
    for z in levels:
        for y in (y0, y1):
            p.beam("orange", (x0, y, z - 0.06), (x1, y, z - 0.06), 0.05, 0.12)
        p.box3("crate", (x0 + 0.03, y0, z), (x1 - 0.03, y1, z + 0.025))


def clutter():
    """What stands and hangs along the back wall."""
    p = P()
    yw = Y1
    # --- left: workbench, vice, pegboard, tool chest
    p.box3("wood", (-10.9, 4.05, 0.86), (-7.7, 4.85, 0.93))
    for x in (-10.8, -9.3, -7.8):
        for y in (4.12, 4.78):
            p.box3("truss", (x - 0.03, y - 0.03, 0), (x + 0.03, y + 0.03, 0.86))
    p.box3("truss", (-10.8, 4.12, 0.20), (-7.8, 4.78, 0.23))
    p.box3("green", (-8.7, 4.10, 0.34), (-7.85, 4.75, 0.86))
    for z in (0.36, 0.52, 0.68):
        p.box3("green", (-8.67, 4.08, z + 0.01), (-7.88, 4.10, z + 0.15))
        p.box3("steel", (-8.42, 4.06, z + 0.09), (-8.12, 4.08, z + 0.105))
    p.box3("grey", (-10.55, 4.10, 0.93), (-10.25, 4.42, 1.00))
    p.box3("grey", (-10.50, 4.00, 1.00), (-10.30, 4.16, 1.14))
    p.box3("grey", (-10.50, 4.22, 1.00), (-10.30, 4.40, 1.14))
    p.tube("steel", [(-10.4, 3.82, 1.05), (-10.4, 4.1, 1.05)], 0.018, 10)
    p.tube("steel", [(-10.53, 3.84, 1.05), (-10.27, 3.84, 1.05)], 0.009, 8)
    for x, y, w, d, h, m in ((-9.8, 4.5, 0.4, 0.28, 0.22, "red"), (-9.2, 4.55, 0.3, 0.2, 0.3, "card"), (-8.9, 4.5, 0.22, 0.2, 0.16, "blue")):
        p.box3(m, (x - w / 2, y - d / 2, 0.93), (x + w / 2, y + d / 2, 0.93 + h))
    p.box3("wood", (-10.9, yw - 0.05, 1.25), (-7.7, yw - 0.02, 2.55))
    for i in range(24):                                    # tools on the pegboard
        x, z = -10.7 + (i % 12) * 0.265, 2.35 - (i // 12) * 0.6
        l = 0.22 + 0.16 * rng.random()
        k = i % 4
        m = ("steel", "red", "black", "yellow")[rng.integers(4)]
        p.tube("steel", [(x, yw - 0.07, z), (x, yw - 0.07, z - l)], 0.009, 6)
        if k == 0:
            p.torus("steel", (x, yw - 0.07, z), (0, 1, 0), 0.028, 0.009, 14, 6)
            p.torus("steel", (x, yw - 0.07, z - l), (0, 1, 0), 0.024, 0.009, 14, 6)
        elif k == 1:
            p.box3("steel", (x - 0.07, yw - 0.095, z - 0.02), (x + 0.07, yw - 0.045, z + 0.03))
            p.tube(m, [(x, yw - 0.07, z - l), (x, yw - 0.07, z - l * 0.5)], 0.015, 8)
        elif k == 2:
            p.tube(m, [(x, yw - 0.07, z), (x, yw - 0.07, z - l * 0.45)], 0.018, 8)
        else:
            p.box3("steel", (x - 0.045, yw - 0.08, z - l), (x + 0.045, yw - 0.06, z - 0.08))
    p.box3("red", (-7.35, 4.2, 0.14), (-6.45, 4.82, 1.12))
    for z in np.arange(0.2, 1.05, 0.15):
        p.box3("red", (-7.32, 4.18, z), (-6.48, 4.2, z + 0.13))
        p.box3("steel", (-7.2, 4.165, z + 0.09), (-6.6, 4.18, z + 0.105))
    for x in (-7.25, -6.55):
        for y in (4.3, 4.72):
            p.cyl("rubber", (x - 0.02, y, 0.07), (x + 0.02, y, 0.07), 0.07)
    # rope coils on wall hooks: the four ropes' colours
    for x, m, r in ((-6.0, "rope_w", 0.013), (-5.3, "rope_b", 0.014), (-4.6, "rope_o", 0.012)):
        p.tube("steel", [(x, yw, 2.62), (x, yw - 0.17, 2.60), (x, yw - 0.18, 2.66)], 0.012, 8)
        coil(p, m, (x, yw - 0.10, 2.32), (0, 1, 0), 0.27, r, 5)
    # drums behind the board's left edge
    for x, m in ((-5.7, "blue"), (-5.05, "blue"), (-5.35, "red")):
        y = 4.45 if m == "blue" else 3.85
        p.lathe(m, [(0.285, 0), (0.29, 0.02), (0.28, 0.04), (0.28, 0.32), (0.292, 0.335), (0.28, 0.35), (0.28, 0.65), (0.292, 0.665), (0.28, 0.68), (0.28, 0.96), (0.29, 0.98), (0.285, 1), (0.27, 0.985), (0.02, 0.985)],
                (x, y, 0), (x, y, 0.88), 40)
    # --- right: gas bottles, spools of rope, the pallet rack
    for x, m in ((3.55, "green"), (3.85, "door"), (4.15, "red")):
        p.lathe(m, [(0.11, 0), (0.115, 0.01), (0.115, 0.82), (0.09, 0.90), (0.04, 0.94), (0.035, 1.0)], (x, 4.7, 0.02), (x, 4.7, 1.55), 28)
        p.lathe("steel", [(0.03, 0), (0.03, 1)], (x, 4.7, 1.55), (x, 4.7, 1.64), 12)
    p.box3("truss", (3.35, 4.56, 0.95), (4.35, 4.585, 1.0))
    spool(p, "rope_w", (5.15, 4.05, 0.62), 0.62, 0.62, 0.016)
    spool(p, "rope_s", (6.15, 4.10, 0.55), 0.55, 0.55, 0.011)
    spool(p, "rope_b", (7.05, 4.15, 0.48), 0.48, 0.50, 0.014)
    for x, m in ((5.0, "rope_s"), (5.75, "rope_w"), (6.5, "rope_o"), (7.2, "rope_b")):
        p.tube("steel", [(x, yw, 2.62), (x, yw - 0.17, 2.60), (x, yw - 0.18, 2.66)], 0.012, 8)
        coil(p, m, (x, yw - 0.10, 2.30), (0, 1, 0), 0.28, 0.012, 5)
    rack(p, 8.0, 13.6, 3.75, 4.8, (0.18, 1.55, 2.95), 3.9)
    for z in (0.205, 1.575, 2.975):
        x = 8.2
        while x < 13.2:
            w, d, h = 0.45 + 0.5 * rng.random(), 0.6 + 0.3 * rng.random(), 0.35 + 0.6 * rng.random()
            if 10.70 < x + w and x < 10.90:
                x = 10.95
            m = ("card", "card", "crate", "blue", "grey", "door")[rng.integers(6)]
            y = 4.28 + 0.1 * rng.normal()
            p.box3(m, (x, y - d / 2, z), (x + w, y + d / 2, z + h))
            if m == "crate":
                for k in np.arange(0.06, h, 0.12):
                    p.box3("wood", (x - 0.01, y - d / 2 - 0.012, z + k), (x + w + 0.01, y - d / 2, z + k + 0.085))
            if m == "card":
                p.box3("wallpaint", (x + 0.1 * w, y - d / 2 - 0.002, z + 0.55 * h), (x + 0.45 * w, y - d / 2, z + 0.8 * h))
            x += w + 0.06 + 0.25 * rng.random()
    # spare test weights on a pallet, in front of the rack
    for x0, y0 in ((3.35, 3.55),):
        for k in range(3):
            p.box3("wood", (x0 + k * 0.42, y0, 0), (x0 + k * 0.42 + 0.1, y0 + 0.8, 0.09))
        for k in range(6):
            p.box3("wood", (x0 - 0.03, y0 + k * 0.142, 0.09), (x0 + 0.97, y0 + k * 0.142 + 0.09, 0.115))
        for i, (a, b, s) in enumerate(((0.22, 0.24, 0.32), (0.68, 0.26, 0.32), (0.45, 0.60, 0.26))):
            c = np.array((x0 + a, y0 + b, 0.115 + s / 2))
            p.box3("grey", c - s / 2, c + s / 2)
            p.box3("yellow", c + (-0.3 * s, -s / 2 - 0.004, -0.2 * s), c + (0.3 * s, -s / 2, 0.2 * s))
            p.torus("steel", c + (0, 0, s / 2 + 0.02), (0, 1, 0), 0.03, 0.008, 18, 8)
    # wall: windows' frames, switchboard, conduits, extinguisher, notice boards
    for x in WINX:
        w0, w1, z0, z1 = x - 1.55, x + 1.55, 3.35, 4.62
        for a, b in (((w0, z0), (w1, z0)), ((w0, z1), (w1, z1)), ((w0, z0), (w0, z1)), ((w1, z0), (w1, z1))):
            p.beam("truss", (a[0], yw - 0.03, a[1]), (b[0], yw - 0.03, b[1]), 0.10, 0.07, up=(0, 1, 0))
        for k in range(1, 5):
            q = w0 + (w1 - w0) * k / 5
            p.beam("truss", (q, yw - 0.02, z0), (q, yw - 0.02, z1), 0.035, 0.035)
        p.beam("truss", (w0, yw - 0.02, (z0 + z1) / 2), (w1, yw - 0.02, (z0 + z1) / 2), 0.035, 0.035)
    p.box3("door", (-7.2, yw - 0.22, 1.35), (-6.6, yw, 2.25))
    p.box3("door", (-7.17, yw - 0.235, 1.38), (-6.63, yw - 0.22, 2.22))
    p.box3("yellow", (-6.96, yw - 0.24, 1.95), (-6.84, yw - 0.235, 2.07))
    for x in (-7.05, -6.9, -6.75):
        p.tube("pvc", [(x, yw - 0.05, 2.25), (x, yw - 0.05, 4.8)], 0.016, 8)
    p.lathe("red", [(0.075, 0), (0.08, 0.03), (0.08, 0.78), (0.05, 0.9), (0.02, 1)], (4.65, yw - 0.12, 0.75), (4.65, yw - 0.12, 1.32), 24)
    p.tube("black", [(4.65, yw - 0.12, 1.30), (4.73, yw - 0.12, 1.36), (4.76, yw - 0.12, 1.15), (4.75, yw - 0.12, 0.95)], 0.012, 8)
    p.box3("red", (4.50, yw - 0.012, 1.5), (4.80, yw, 1.8))
    for x, w in ((3.6, 0.5), (4.25, 0.36)):
        p.box3("wallpaint", (x - w / 2, yw - 0.012, 1.85), (x + w / 2, yw, 1.85 + 1.35 * w))
    # stand of the measuring board
    x0, x1, z0, z1 = BOARD
    y = BOARD_Y
    for a, b in (((x0, z0), (x1, z0)), ((x0, z1), (x1, z1)), ((x0, z0), (x0, z1)), ((x1, z0), (x1, z1))):
        p.beam("truss", (a[0], y + 0.03, a[1]), (b[0], y + 0.03, b[1]), 0.07, 0.07, up=(0, 1, 0))
    for x in np.linspace(x0, x1, 5):
        p.beam("truss", (x, y + 0.06, 0.03), (x, y + 0.06, z1), 0.05, 0.05)
        p.beam("truss", (x, y + 0.08, 2.9), (x, y + 1.05, 0.03), 0.045, 0.045)
        p.beam("truss", (x, y - 0.35, 0.03), (x, y + 1.1, 0.03), 0.06, 0.06)
    p.box3("truss", (x0, y + 0.012, z0), (x1, y + 0.02, z1))
    return p.make("clutter", 0.0, dirt=True)


WINX = (-9.3, -4.9, 5.0, 11.0)


def room(tmp):
    os.makedirs(OUT, exist_ok=True)
    T = lambda n: os.path.join(tmp, n)
    fl = quad("floor", (X0, Y0, 0), (X1, Y0, 0), (X1, Y1, 0), (X0, Y1, 0), picture("floor", T("a_floor.png")))
    wl = quad("wall", (X0, Y1, 0), (X1, Y1, 0), (X1, Y1, H), (X0, Y1, H), picture("wall", T("a_wall.png")))
    x0, x1, z0, z1 = BOARD
    bd = quad("board", (x0, BOARD_Y, z0), (x1, BOARD_Y, z0), (x1, BOARD_Y, z1), (x0, BOARD_Y, z1), picture("board", T("a_board.png")))
    win = P()
    for x in WINX:
        win.box3("window", (x - 1.52, Y1 - 0.012, 3.38), (x + 1.52, Y1 - 0.006, 4.60))
    windows = win.make("windows", 0.0, dirt=True)
    return dict(floor=fl, wall=wl, board=bd, windows=windows, shell=shell(), clutter=clutter())


def bake(sc, ob, W, Hh, samples, color, log):
    """Diffuse light (times the colour if `color`) into a float picture; rows from the bottom."""
    img = bpy.data.images.new("bake_" + ob.name, W, Hh, float_buffer=True, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    for m in ob.data.materials:
        nt = m.node_tree
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = img
        for q in nt.nodes:
            q.select = False
        n.select = True
        nt.nodes.active = n
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    sc.cycles.samples = samples
    b = sc.render.bake
    b.use_pass_direct = b.use_pass_indirect = True
    b.use_pass_color = color
    b.margin = 8
    assert bpy.ops.object.bake(type="DIFFUSE") == {"FINISHED"}
    px = np.empty(4 * W * Hh, dtype=np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(Hh, W, 4)[::-1, :, :3]                # row 0 at the top
    log("baked", ob.name, W, Hh, "mean", px.reshape(-1, 3).mean(0).round(3), "99 %", np.percentile(px, 99).round(2))
    return px


def unwrap(ob, margin):
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    ob.data.uv_layers.new(name="UVMap")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=margin, area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")


def env(sc, path, log):
    """What the props reflect: the room from the middle of the test area, linear light."""
    cam = bpy.data.cameras.new("Env")
    cam.type = "PANO"
    cam.panorama_type = "EQUIRECTANGULAR"
    ob = bpy.data.objects.new("Env", cam)
    ob.location = (0.3, -1.6, 1.7)
    ob.rotation_euler = (math.pi / 2, 0, -math.pi / 2)    # the picture's middle looks along +x
    sc.collection.objects.link(ob)
    sc.camera = ob
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 512, 256, 100
    sc.cycles.samples = 512
    sc.view_settings.view_transform = "Raw"
    sc.render.image_settings.file_format = "HDR"
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    log("saved env.hdr", f"{os.path.getsize(path) / 1e6:.2f} MB")


VIEWS = {"cam": ((2.2, -4.8, 2.0), (0, 0, 1.5)), "multi": ((1.4, -6.4, 2.3), (0, 0, 1.8)), "pole": ((0.75, -2.3, 1.55), (0, -0.15, 0.3)),
         "tow": ((-5.5, -8.0, 4.0), (-4.3, 0, 0.3)), "left": ((-3.5, -5.5, 1.8), (-5.5, 3, 1.4)), "right": ((3.0, -5.5, 1.8), (6.5, 3, 1.5))}


def main():
    pos, kw = args()
    log = Log(kw.get("log", os.path.join(HERE, "workshop.log")))
    tmp = kw["tmp"]
    try:
        sc = reset()
        full = kw.get("quality") == "full"
        if "preview" in pos:
            sc.view_settings.view_transform = "AgX"
            if "props" in pos:                             # each prop in place on a plain floor, and close
                obs = {o.name: o for o in props()}
                g = quad("g", (-40, -40, 0), (40, -40, 0), (40, 40, 0), (-40, 40, 0), material("wallpaint"))
                for o in obs.values():
                    o.hide_render = True
                from mathutils import Vector
                w = bpy.data.worlds.new("World")
                sc.world = w
                w.use_nodes = True
                w.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.6, 0.65, 1)
                w.node_tree.nodes["Background"].inputs[1].default_value = 0.6
                d = bpy.data.lights.new("s", "SUN")
                d.energy, d.angle = 3.0, 0.2
                s = bpy.data.objects.new("s", d)
                s.rotation_euler = Vector((0.4, -0.55, 0.9)).to_track_quat("Z", "Y").to_euler()
                sc.collection.objects.link(s)
                shots = [("tug_a", ["tug", "wheel_0", "wheel_1", "wheel_2", "wheel_3"], (-3.6, -5.2, 2.6), (2.0, 0, 0.8)),
                         ("tug_b", ["tug", "wheel_0", "wheel_1", "wheel_2", "wheel_3"], (8.6, -4.4, 2.0), (2.2, 0, 0.9)),
                         ("gantry", ["gantry"], (2.2, -5.4, 2.0), (0, 0, 1.6)), ("testrack", ["testrack"], (4.0, -8.4, 2.6), (0, 0, 1.7)), ("clamp", ["clamp"], (0.25, -0.35, 0.10), (0, 0, 0.05)),
                         ("weight", ["weight"], (1.6, -2.4, 1.3), (0, 0, 0.0)), ("bollard", ["bollard", "ring"], (0.7, -1.7, 1.2), (0, 0, 0.55)),
                         ("barstand", ["barstand"], (2.4, -3.6, 1.9), (0, 0, 1.2)), ("post", ["post"], (1.1, -1.9, 1.7), (-0.2, 0, 0.8))]
                for n, names, loc, tgt in shots:
                    for q in names:
                        obs[q].hide_render = False
                    g.hide_render = n in ("clamp", "weight")
                    camera(sc, loc, tgt, 34)
                    render(sc, os.path.join(tmp, f"p_{n}.png"), 640, 400, 48)
                    for q in names:
                        obs[q].hide_render = True
            else:
                R = room(tmp)
                lights(sc)
                log("triangles", {k: sum(len(q.vertices) - 2 for q in o.data.polygons) for k, o in R.items()})
                for n, (loc, tgt) in VIEWS.items():
                    camera(sc, loc, tgt, 40)
                    render(sc, os.path.join(tmp, f"r_{n}.png"), 640, 400, 64)
        elif "props" in pos:
            export(props(), os.path.join(OUT, "props.glb"), log)
        else:
            R = room(tmp)
            R["lamps"] = lights(sc)
            env(sc, os.path.join(OUT, "env.hdr"), log)
            k = 1 if full else 4
            unwrap(R["clutter"], 0.0006)
            unwrap(R["shell"], 0.0012)
            log("unwrapped")
            sc.cycles.use_denoising = False
            for n, W, Hh, spp, color in (("floor", 1024, 531, 1024, False), ("wall", 1024, 235, 1024, False), ("board", 660, 420, 1024, False),
                                         ("clutter", 4096, 4096, 256, True), ("shell", 2048, 2048, 256, True)):
                a = bake(sc, R[n], W // k, Hh // k, spp // k, color, log)
                np.save(os.path.join(tmp, f"light_{n}.npy"), a.astype(np.float16))
            for o in R.values():
                for m in o.data.materials:                  # geometry only
                    for q in [q for q in m.node_tree.nodes if q.type == "TEX_IMAGE"]:
                        m.node_tree.nodes.remove(q)
            for o in (R["clutter"], R["shell"], R["windows"], R["lamps"]):
                m = bpy.data.materials.new("x_" + o.name)
                o.data.materials.clear()
                o.data.materials.append(m)
                o.data.polygons.foreach_set("material_index", np.zeros(len(o.data.polygons), dtype=np.int32))
            export(list(R.values()), os.path.join(OUT, "room.glb"), log)
        log("DONE")
    except Exception:
        import traceback
        log(traceback.format_exc())
        log("FAILED")


if __name__ == "__main__":
    main()
