"""Shared helpers of the bungee scene's Blender scripts (run inside Blender, see README.md here)."""
import math
import os
import sys
import time

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "public", "bungee"))

# scene constants shared with demo/rope/bungeeShape.ts and demo/bungee/ (metres)
DECK_Z = 50.0
# direction towards the sun, Blender axes (x downstream, y along the bridge, z up)
SUN_AZ, SUN_EL = math.radians(-28.0), math.radians(36.0)
SUN_DIR = np.array([math.cos(SUN_EL) * math.cos(SUN_AZ), math.cos(SUN_EL) * math.sin(SUN_AZ), math.sin(SUN_EL)])


def args():
    """Arguments after `--`: positional ones, and key=value ones as a dict."""
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return [q for q in a if "=" not in q], dict(q.split("=", 1) for q in a if "=" in q)


class Log:
    """The Store build of Blender has no console output: everything goes to a file."""
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")
        self.t0 = time.time()

    def __call__(self, *a):
        self.f.write(f"[{time.time() - self.t0:6.1f}] " + " ".join(str(q) for q in a) + "\n")
        self.f.flush()


# --- noise -------------------------------------------------------------------------------------
def _hash(ix, iy, iz, seed):
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + iz.astype(np.int64) * 2147483647
         + seed * 974634777) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return h ^ (h >> 16)


def noise3(p, seed=0):
    """Gradient noise, about -1..1. p: (..., 3)."""
    p = np.asarray(p, dtype=np.float64)
    i = np.floor(p).astype(np.int64)
    f = p - i
    u = f * f * f * (f * (f * 6 - 15) + 10)
    out = np.zeros(p.shape[:-1])
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = _hash(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz, seed)
                a = (h & 0xFFFF) / 65536.0 * 2 * np.pi
                z = ((h >> 16) & 0xFFFF) / 32768.0 - 1.0
                r = np.sqrt(np.maximum(1 - z * z, 0))
                g = (r * np.cos(a)) * (f[..., 0] - dx) + (r * np.sin(a)) * (f[..., 1] - dy) + z * (f[..., 2] - dz)
                w = (u[..., 0] if dx else 1 - u[..., 0]) * (u[..., 1] if dy else 1 - u[..., 1]) * \
                    (u[..., 2] if dz else 1 - u[..., 2])
                out += w * g
    return out * 1.6


def fbm(p, octaves=5, seed=0, gain=0.5, lac=2.03, ridged=False):
    p = np.asarray(p, dtype=np.float64)
    s, a, tot = 0.0, 1.0, 0.0
    for o in range(octaves):
        n = noise3(p, seed + 17 * o)
        if ridged:
            n = 1 - 2 * np.abs(n)
        s = s + a * n
        tot += a
        a *= gain
        p = p * lac
    return s / tot


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


# --- meshes ------------------------------------------------------------------------------------
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    sc.cycles.device = "GPU"
    sc.cycles.use_denoising = True
    sc.view_settings.view_transform = "AgX"
    return sc


def mesh_object(name, verts, faces, uvs=None, mat=None, smooth_shade=True, colors=None):
    """uvs and colors per vertex."""
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts).tolist(), [], [tuple(int(i) for i in f) for f in faces])
    if uvs is not None:
        lay = me.uv_layers.new(name="UVMap")
        idx = np.empty(len(me.loops), dtype=np.int64)
        me.loops.foreach_get("vertex_index", idx)
        lay.data.foreach_set("uv", np.asarray(uvs, dtype=np.float32)[idx].ravel())
    if colors is not None:
        att = me.color_attributes.new("Color", "FLOAT_COLOR", "POINT")
        c = np.ones((len(verts), 4), dtype=np.float32)
        c[:, :np.asarray(colors).shape[1]] = colors
        att.data.foreach_set("color", c.ravel())
    if smooth_shade:
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if mat:
        me.materials.append(mat)
    return ob


def grid_faces(nu, nv):
    a = np.arange((nu - 1) * nv).reshape(nu - 1, nv)[:, :-1].ravel()
    return np.stack([a, a + nv, a + nv + 1, a + 1], axis=1)


# --- light -------------------------------------------------------------------------------------
def add_sun_and_sky(sc, clouds=True, sun_strength=7.5, sky_strength=1.5):
    sun = bpy.data.lights.new("Sun", "SUN")
    sun.energy = sun_strength
    sun.angle = math.radians(0.6)
    sun.color = (1.0, 0.91, 0.78)
    ob = bpy.data.objects.new("Sun", sun)
    from mathutils import Vector
    ob.rotation_euler = Vector(SUN_DIR.tolist()).to_track_quat("Z", "Y").to_euler()
    sc.collection.objects.link(ob)

    w = bpy.data.worlds.new("World")
    sc.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    N, L = nt.nodes, nt.links
    outn = N.new("ShaderNodeOutputWorld")
    bg = N.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = sky_strength
    # a clear-sky gradient of our own (cheap, no surprises between Blender versions): deep blue
    # overhead, pale at the horizon, a warm glow round the sun
    geo = N.new("ShaderNodeTexCoord")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Generated"], sep.inputs[0])
    ramp = N.new("ShaderNodeValToRGB")
    L.new(sep.outputs["Z"], ramp.inputs[0])
    cr = ramp.color_ramp
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.62, 0.72, 0.82, 1)
    cr.elements[1].position = 1.0
    cr.elements[1].color = (0.055, 0.16, 0.42, 1)
    for pos, col in ((0.06, (0.52, 0.67, 0.84, 1)), (0.22, (0.25, 0.45, 0.76, 1)), (0.5, (0.11, 0.26, 0.58, 1))):
        e = cr.elements.new(pos)
        e.color = col
    dot = N.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    dot.inputs[1].default_value = SUN_DIR.tolist()
    L.new(geo.outputs["Generated"], dot.inputs[0])

    def math_node(op, a, b=None):
        n = N.new("ShaderNodeMath")
        n.operation = op
        for i, q in enumerate((a, b)):
            if q is None:
                continue
            if isinstance(q, (int, float)):
                n.inputs[i].default_value = q
            else:
                L.new(q, n.inputs[i])
        return n.outputs[0]

    glow = math_node("POWER", math_node("MAXIMUM", dot.outputs["Value"], 0.0), 14.0)
    mixg = N.new("ShaderNodeMix")
    mixg.data_type = "RGBA"
    mixg.blend_type = "ADD"
    L.new(math_node("MULTIPLY", glow, 0.5), mixg.inputs["Factor"])
    L.new(ramp.outputs[0], mixg.inputs["A"])
    mixg.inputs["B"].default_value = (1.0, 0.78, 0.5, 1)
    col = mixg.outputs["Result"]
    if clouds:
        # thin high clouds on a plane above: direction / height, stretched, domain-warped fbm
        den = math_node("ADD", math_node("MAXIMUM", sep.outputs["Z"], 0.0), 0.09)
        comb = N.new("ShaderNodeCombineXYZ")
        L.new(math_node("MULTIPLY", math_node("DIVIDE", sep.outputs["X"], den), 0.34), comb.inputs[0])
        L.new(math_node("DIVIDE", sep.outputs["Y"], den), comb.inputs[1])
        nz = N.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 1.15
        nz.inputs["Detail"].default_value = 9.0
        nz.inputs["Roughness"].default_value = 0.58
        nz.inputs["Distortion"].default_value = 0.55
        L.new(comb.outputs[0], nz.inputs["Vector"])
        cov = N.new("ShaderNodeMapRange")
        cov.interpolation_type = "SMOOTHSTEP"
        cov.inputs["From Min"].default_value = 0.50
        cov.inputs["From Max"].default_value = 0.78
        L.new(nz.outputs[0], cov.inputs["Value"])
        fade = N.new("ShaderNodeMapRange")
        fade.interpolation_type = "SMOOTHSTEP"
        fade.inputs["From Min"].default_value = 0.0
        fade.inputs["From Max"].default_value = 0.16
        L.new(sep.outputs["Z"], fade.inputs["Value"])
        mixc = N.new("ShaderNodeMix")
        mixc.data_type = "RGBA"
        L.new(math_node("MULTIPLY", math_node("MULTIPLY", cov.outputs[0], fade.outputs[0]), 0.82), mixc.inputs["Factor"])
        L.new(col, mixc.inputs["A"])
        mixc.inputs["B"].default_value = (1.05, 1.0, 0.95, 1)
        col = mixc.outputs["Result"]
    L.new(col, bg.inputs["Color"])
    L.new(bg.outputs[0], outn.inputs[0])


def camera(sc, loc, target, fov_deg=40.0):
    from mathutils import Vector
    cam = bpy.data.cameras.new("Cam")
    cam.sensor_fit = "VERTICAL"
    cam.angle_y = math.radians(fov_deg)
    cam.clip_end = 20000
    ob = bpy.data.objects.new("Cam", cam)
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(ob)
    sc.camera = ob
    return ob


def render(sc, path, w, h, samples):
    sc.render.resolution_x, sc.render.resolution_y = w, h
    sc.render.resolution_percentage = 100
    sc.cycles.samples = samples
    sc.render.image_settings.file_format = "PNG"
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
