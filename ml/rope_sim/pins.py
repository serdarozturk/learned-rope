"""Rope over several rigid pins (bars), same-direction (U, L) and reverse (S) bends.

The centreline is a planar curve (y-z plane, pins along x) of straight pieces and arcs, given
by its curvature over the rest arc length s. Wrapping lays the rope onto each pin from the
middle of its arc outwards, as bend.py does; the rope is not stretched by that motion. Then the
clamps are pulled outward along their own legs with the pins fixed, until the rope breaks.

The single-pin test (bend.py) is kept as it is; one pin with a 180 deg wrap must reproduce it.
"""
import time
from dataclasses import dataclass

import numpy as np
import warp as wp

from .bend import _smooth
from .geometry import RopeSpec
from .solver import RopeSim, SimConfig, closest_seg_seg, diff, thinned_radius


@dataclass
class PinPath:
    """Straight leg, then for each pin an arc of `angles[k]` (rad, the sign is the bend
    direction) with straight gaps in between, then the second leg."""
    pin_radius: float
    angles: tuple
    gaps: tuple = ()      # len(angles) - 1 straight lengths between the arcs (m)

    def build(self, length, d_rope, clearance):
        Rc = self.pin_radius + 0.5 * d_rope + clearance
        arcs = [abs(a) * Rc for a in self.angles]
        assert len(self.gaps) == len(arcs) - 1
        leg = 0.5 * (length - sum(arcs) - sum(self.gaps))
        assert leg > 0, "specimen shorter than the path"
        s, kappa, mids = [0.0, leg], [0.0], []
        for k, (arc, a) in enumerate(zip(arcs, self.angles)):
            mids.append(s[-1] + 0.5 * arc)
            s.append(s[-1] + arc)
            kappa.append(np.sign(a) / Rc)
            s.append(s[-1] + (self.gaps[k] if k < len(self.gaps) else leg))
            kappa.append(0.0)
        return dict(Rc=Rc, leg=leg, s=np.array(s), kappa=np.array(kappa), mids=np.array(mids),
                    signs=np.sign(self.angles))


def path_length(path: PinPath, d_rope, lay, clamp_len=3e-3):
    """Specimen length with legs of >= 2 lay lengths and >= 6 d, as in bend.bend_length."""
    Rc = path.pin_radius + 0.5 * d_rope
    return 2.0 * (clamp_len + max(2.0 * lay, 6.0 * d_rope)) + sum(abs(a) for a in path.angles) * Rc + sum(path.gaps)


def wrapped(c, lam):
    """Break points s with the fraction lam of every arc laid on its pin (from its middle)."""
    s = c["s"].copy()
    for k, m in enumerate(c["mids"]):
        s[2 * k + 1: 2 * k + 3] = m + lam * (c["s"][2 * k + 1: 2 * k + 3] - m)
    return s


def curve_point(s_q, s, kappa, start):
    """(y, z, angle) at arc length s_q; tangent (sin a, cos a) in (y, z). start = (y, z, a)."""
    y, z, a = start
    for k in range(len(kappa)):
        h = min(s_q, s[k + 1]) - s[k]
        if h < 0.0:   # not at 0: before wrapping the arcs have no length, but the rope goes on
            break
        kl = kappa[k]
        if abs(kl) < 1e-9:
            y, z = y + h * np.sin(a), z + h * np.cos(a)
        else:
            a1 = a + kl * h
            y, z = y + (np.cos(a) - np.cos(a1)) / kl, z + (np.sin(a1) - np.sin(a)) / kl
            a = a1
    return y, z, a


def curve_start(s, kappa):
    """Start of the curve such that its middle stays where the straight rope's middle is
    (y = 0, z = length / 2) and the ends turn equally."""
    a0 = -0.5 * float(np.sum(kappa * np.diff(s)))
    y, z, _ = curve_point(0.5 * s[-1], s, kappa, (0.0, 0.0, a0))
    return -y, 0.5 * s[-1] - z, a0


@wp.func
def curve_map(xr: wp.vec3d, s: wp.array(dtype=wp.float64), kappa: wp.array(dtype=wp.float64),
              n: int, start: wp.vec3d):
    """Position of the rest point xr (straight rope along z) and the curve angle there."""
    y = start[0]
    z = start[1]
    a = start[2]
    for k in range(n):
        h = wp.min(xr[2], s[k + 1]) - s[k]
        if h > wp.float64(0.0) or k == 0:
            kl = kappa[k]
            if wp.abs(kl) < wp.float64(1.0e-9):
                y = y + h * wp.sin(a)
                z = z + h * wp.cos(a)
            else:
                a1 = a + kl * h
                y = y + (wp.cos(a) - wp.cos(a1)) / kl
                z = z + (wp.sin(a1) - wp.sin(a)) / kl
                a = a1
    return wp.vec4d(xr[0], y + xr[1] * wp.cos(a), z - xr[1] * wp.sin(a), a)


@wp.kernel
def drive_path(x: wp.array(dtype=wp.vec3d), x_rest: wp.array(dtype=wp.vec3d), flag: wp.array(dtype=int),
               vref: wp.array(dtype=wp.vec3), s: wp.array(dtype=wp.float64), kappa: wp.array(dtype=wp.float64),
               n: int, start: wp.vec3d, s_next: wp.array(dtype=wp.float64),
               kappa_next: wp.array(dtype=wp.float64), start_next: wp.vec3d,
               dt: float, length: wp.float64, u0: wp.float64, u1: wp.float64, v0: float, v1: float,
               pulling: int):
    """Clamped particles follow the curve plus the clamp displacements u0, u1 along the rope.
    Reference velocity for damping: the wrapping motion, then sliding along the curve with the
    clamp speeds interpolated over the length."""
    i = wp.tid()
    p = curve_map(x_rest[i], s, kappa, n, start)
    t = wp.vec3d(wp.float64(0.0), wp.sin(p[3]), wp.cos(p[3]))
    if flag[i] == 1:
        x[i] = wp.vec3d(p[0], p[1], p[2]) + t * u0
    if flag[i] == 2:
        x[i] = wp.vec3d(p[0], p[1], p[2]) + t * u1
    if pulling == 0:
        pn = curve_map(x_rest[i], s_next, kappa_next, n, start_next)
        vref[i] = wp.vec3(wp.vec3d(pn[0] - p[0], pn[1] - p[1], pn[2] - p[2])) / dt
    else:
        f = float(x_rest[i][2] / length)
        vref[i] = wp.vec3(t) * (v0 * (1.0 - f) + v1 * f)


@wp.kernel
def turn_clamps(q: wp.array(dtype=wp.quat), q_rest: wp.array(dtype=wp.quat), clamped: wp.array(dtype=int),
                end: wp.array(dtype=int), a0: float, a1: float):
    i = wp.tid()
    if clamped[i] != 0:
        a = a0
        if end[i] != 0:
            a = a1
        q[i] = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), -a) * q_rest[i]


@wp.kernel
def solve_pins(x: wp.array(dtype=wp.vec3d), x_prev: wp.array(dtype=wp.vec3d), w: wp.array(dtype=float),
               p0: wp.array(dtype=int), p1: wp.array(dtype=int), broken: wp.array(dtype=int),
               radius: wp.array(dtype=float), rest_len: wp.array(dtype=float), poisson: wp.array(dtype=float),
               centre: wp.array(dtype=wp.vec3d), pin_dx: wp.array(dtype=wp.vec3), R: float, mu: float,
               delta: wp.array(dtype=wp.vec3), count: wp.array(dtype=float),
               pin_force: wp.array(dtype=wp.vec3), dissip: wp.array(dtype=float), dt: float):
    """solver.solve_pin for several pins."""
    i, k = wp.tid()
    if broken[i] != 0:
        return
    a0 = p0[i]
    a1 = p1[i]
    xa0 = diff(x[a0], centre[k])
    xa1 = diff(x[a1], centre[k])
    ax = wp.vec3(1.0, 0.0, 0.0)
    st = closest_seg_seg(xa0, xa1, -ax, ax)
    s = st[0]
    sep = xa0 * (1.0 - s) + xa1 * s - ax * (2.0 * st[1] - 1.0)
    dist = wp.length(sep)
    ri = thinned_radius(xa0, xa1, rest_len[i], radius[i], poisson[i])
    depth = R + ri - dist
    if depth <= 0.0 or dist < 1.0e-12:
        return
    n = sep / dist
    wa0 = w[a0] * (1.0 - s)
    wa1 = w[a1] * s
    W = wa0 * (1.0 - s) + wa1 * s
    if W == 0.0:
        return
    rel = diff(x[a0], x_prev[a0]) * (1.0 - s) + diff(x[a1], x_prev[a1]) * s - pin_dx[k]
    rel_t = rel - n * wp.dot(rel, n)
    lt = wp.length(rel_t)
    fric = rel_t
    if lt > mu * depth:
        fric = rel_t * (mu * depth / lt)
        wp.atomic_add(dissip, 2, mu * depth / (W * dt * dt) * (lt - mu * depth))
    corr = (n * depth - fric) / W
    wp.atomic_add(delta, a0, corr * wa0)
    wp.atomic_add(delta, a1, corr * wa1)
    wp.atomic_add(count, a0, 1.0)
    wp.atomic_add(count, a1, 1.0)
    wp.atomic_add(pin_force, k, -corr / (dt * dt))


class PinsSim(RopeSim):
    def setup_pins(self, path: PinPath, mu_pin, wrap_time):
        d = self.device
        c = path.build(self.spec.length, self.spec.diameter(), 0.02 * self.spec.diameter())
        self.curve = c
        self.bend = dict(c, R=path.pin_radius, mu=mu_pin, t=0.0, T=wrap_time, lam=0.0, pulling=0,
                         pin_v=0.0, u=[0.0, 0.0], v=[0.0, 0.0])
        self.cs = wp.array(wrapped(c, 0.0), dtype=wp.float64, device=d)
        self.cs_next = wp.clone(self.cs)
        self.ck = wp.array(c["kappa"], dtype=wp.float64, device=d)
        self.n_pins = len(c["mids"])
        self.pin_force = wp.zeros(self.n_pins, dtype=wp.vec3, device=d)
        self.centres = self._centres(0.0)
        self.pin_c = wp.array(self.centres, dtype=wp.vec3d, device=d)
        self.pin_dx = wp.zeros(self.n_pins, dtype=wp.vec3, device=d)
        self.q_rest = wp.clone(self.q)
        z = self.x_rest.numpy()[self.np_p0, 2]
        self.clamped_i = wp.array(self.clamped_seg.astype(np.int32), dtype=int, device=d)
        self.seg_end = wp.array((z > 0.5 * self.spec.length).astype(np.int32), dtype=int, device=d)
        self.use_vref = 1
        self.pull_speed = 0.0

    def _centres(self, lam):
        c = self.curve
        s = wrapped(c, lam)
        st = curve_start(s, c["kappa"])
        out = []
        for m, sg in zip(c["mids"], c["signs"]):
            y, z, a = curve_point(m, s, c["kappa"], st)
            out.append([0.0, y + sg * c["Rc"] * np.cos(a), z - sg * c["Rc"] * np.sin(a)])
        return np.array(out)

    def start_pull(self, v0, v1):
        b = self.bend
        b.update(pulling=1, lam=1.0, v=[v0, v1])
        self.pin_dx.zero_()

    def _advance_drive(self, dt):
        b = self.bend
        if b["pulling"]:
            b["u"] = [u + v * dt for u, v in zip(b["u"], b["v"])]
            return
        b["t"] += dt
        b["lam"] = _smooth(b["t"] / b["T"])
        new = self._centres(b["lam"])
        self.pin_dx.assign((new - self.centres).astype(np.float32))
        self.pin_c.assign(new)
        self.centres = new

    def _drive(self, dt):
        b, c = self.bend, self.curve
        lam = b["lam"]
        nxt = lam if b["pulling"] else _smooth((b["t"] + dt) / b["T"])
        s, s2 = wrapped(c, lam), wrapped(c, nxt)
        st, st2 = curve_start(s, c["kappa"]), curve_start(s2, c["kappa"])
        if not b["pulling"] or b["u"][1] == b["v"][1] * dt:   # no upload once the wrap is done
            self.cs.assign(s)
            self.cs_next.assign(s2)
        wp.launch(drive_path, self.n_particles,
                  inputs=[self.x, self.x_rest, self.flag, self.vref, self.cs, self.ck, len(c["kappa"]),
                          wp.vec3d(*st), self.cs_next, self.ck, wp.vec3d(*st2), dt, self.spec.length, b["u"][0], b["u"][1],
                          b["v"][0], b["v"][1], b["pulling"]], device=self.device)
        turn = float(np.sum(c["kappa"] * np.diff(s)))
        wp.launch(turn_clamps, self.n_segments,
                  inputs=[self.q, self.q_rest, self.clamped_i, self.seg_end, st[2], st[2] + turn],
                  device=self.device)

    def pin_centre(self):
        return None   # the pins live in self.pin_c

    def _solve_pin(self, pin_c, pin_dx, dt):
        b = self.bend
        wp.launch(solve_pins, (self.n_segments, self.n_pins),
                  inputs=[self.x, self.x_prev, self.w, self.p0, self.p1, self.broken, self.radius, self.rest_len,
                          self.poisson, self.pin_c, self.pin_dx, b["R"], b["mu"], self.delta, self.count,
                          self.pin_force, self.dissip, dt], device=self.device)


class SpanProbe:
    """Tension in each straight span (leg, gaps, leg): fiber tensions across a material plane
    in the middle of the span, projected on the span direction."""

    def __init__(self, sim):
        c = sim.curve
        xr = sim.x_rest.numpy()
        self.p0, self.p1 = sim.np_p0, sim.np_p1
        za, zb = xr[self.p0, 2], xr[self.p1, 2]
        lo, hi = np.minimum(za, zb), np.maximum(za, zb)
        st = curve_start(c["s"], c["kappa"])
        self.planes = []
        for k in range(0, len(c["kappa"]), 2):
            sm = 0.5 * (c["s"][k] + c["s"][k + 1])
            a = curve_point(sm, c["s"], c["kappa"], st)[2]
            self.planes.append((np.where((lo < sm) & (hi >= sm))[0], np.array([0.0, np.sin(a), np.cos(a)])))

    def measure(self, sim):
        x, T = sim.x.numpy(), sim.tension.numpy().astype(np.float64)
        out = []
        for cs, t in self.planes:
            d = x[self.p1[cs]] - x[self.p0[cs]]
            out.append(float(np.sum(T[cs] * np.abs(d @ t) / np.maximum(np.linalg.norm(d, axis=1), 1e-12))))
        return out


def run_pins(spec: RopeSpec, path: PinPath, mu_pin=0.2, seed=0, pull="both", max_load=None, iterations=None,
             max_strain=None, wrap_substeps=40000, settle_substeps=4000, substeps_per_frame=100, verbose=True):
    """pull "both": the two clamps move apart at the same speed (strength test). "one": clamp 0
    is held, so the rope slides over every pin towards clamp 1 (capstan check).
    max_load: stop at this tension (N) in the pulled leg."""
    from .tensile import QS_CFG, QS_SPEED
    cfg = SimConfig(seed=seed, iterations=iterations or spec.solver_iterations, **QS_CFG)
    sim = PinsSim(spec, cfg)
    sim.setup_pins(path, mu_pin, wrap_substeps * cfg.dt)
    probe = SpanProbe(sim)
    half = 0.5 * spec.length - cfg.clamp_len
    if max_strain is None:
        max_strain = spec.max_strain or 6.0 * spec.material.break_strain
    rec = dict(phase=[], u=[], spans=[], pin_force=[], n_broken=[], x=[], tension=[], broken=[])
    t0 = time.time()

    def record(phase):
        rec["phase"].append(phase)
        rec["u"].append(list(sim.bend["u"]))
        rec["spans"].append(probe.measure(sim))
        rec["pin_force"].append(sim.pin_force.numpy() / substeps_per_frame)
        br = sim.broken.numpy()
        rec["n_broken"].append(int(br.sum()))
        rec["x"].append(sim.x.numpy().astype(np.float32))
        rec["tension"].append(sim.tension.numpy().astype(np.float32))
        rec["broken"].append(br.astype(np.uint8))

    n_wrap = (wrap_substeps + settle_substeps) // substeps_per_frame
    for f in range(n_wrap):
        sim.frame(substeps_per_frame)
        if f % 10 == 0 or f == n_wrap - 1:
            record(0)
        if verbose and f % 100 == 0:
            print(f"  wrap {f:4d} lam {sim.bend['lam']:.3f} spans " + " ".join(f"{v:7.1f}" for v in rec["spans"][-1])
                  + f" N broken {rec['n_broken'][-1]}", flush=True)

    # same stretching rate as the single-pin test: each half of the rope is pulled at v
    n = max(96000, max_strain * half / (QS_SPEED * sim.min_wave_speed * cfg.dt))
    v = max_strain * half / (n * cfg.dt)
    sim.start_pull(-v if pull == "both" else 0.0, v)
    peak, below = 0.0, 0
    for f in range(int(np.ceil(n / substeps_per_frame))):
        sim.frame(substeps_per_frame)
        record(1)
        legs = rec["spans"][-1][0], rec["spans"][-1][-1]
        load = 0.5 * sum(legs) if pull == "both" else legs[1]
        peak = max(peak, load)
        # as in bend.py: loose ends keep some load after rupture, so stop at half the peak
        below = below + 1 if rec["n_broken"][-1] > 0 and load < 0.5 * peak else 0
        if verbose and f % 50 == 0:
            print(f"  pull {f:4d} u {1e3 * v * (f + 1) * substeps_per_frame * cfg.dt:6.2f} mm spans "
                  + " ".join(f"{q:8.1f}" for q in rec["spans"][-1]) + f" N broken {rec['n_broken'][-1]}", flush=True)
        if below >= 10 or (max_load is not None and load >= max_load):
            break

    out = {k: np.array(q) for k, q in rec.items()}
    xr = sim.x_rest.numpy()
    c = sim.curve
    out.update(name=spec.name, pin_radius=path.pin_radius, angles=np.array(path.angles), gaps=np.array(path.gaps),
               mu_pin=mu_pin, d_rope=spec.diameter(), curve_s=c["s"], curve_kappa=c["kappa"], centres=sim.centres,
               seg_s=0.5 * (xr[sim.np_p0, 2] + xr[sim.np_p1, 2]), p0=sim.np_p0, p1=sim.np_p1,
               fiber=sim.fiber.numpy(), radius=sim.radius.numpy(), break_time=sim.break_time.numpy(),
               elapsed=time.time() - t0, peak=peak)
    return out


def first_breaks(res):
    """Where the first quarter of the breaks happened: pin1, pin2, ..., gap, leg, clamp."""
    bt = res["break_time"]
    hit = np.where(bt >= 0)[0]
    out = {}
    if len(hit) == 0:
        return out
    s, kap, pad = res["curve_s"], res["curve_kappa"], 0.5 * res["d_rope"]
    for i in hit[np.argsort(bt[hit])][: max(1, len(hit) // 4)]:
        q = res["seg_s"][i]
        name = "clamp" if min(q, s[-1] - q) < 5e-3 else ("leg" if q < s[1] or q > s[-2] else "gap")
        for k in range(1, len(kap), 2):
            if s[k] - pad <= q <= s[k + 1] + pad:
                name = f"pin{(k + 1) // 2}"
        out[name] = out.get(name, 0) + 1
    return out
