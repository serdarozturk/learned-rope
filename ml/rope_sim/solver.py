"""Fiber-level rope solver: XPBD Cosserat rods (Kugelstadt & Schoemer 2016) on Warp.

Per fiber: particles (positions) and one orientation quaternion per segment.
Constraints, solved with red/black Gauss-Seidel along each fiber:
  * stretch/shear  C = (p1 - p0) - L * d3(q)       compliance L / (EA * g(eps))
  * bend/twist     Omega = conj(qa) * qb - Omega0  compliance L / (4 EI), L / (4 GJ)
  * fiber-fiber contact (capsules) with Coulomb friction, Jacobi + averaging
Fibers break per segment when strain exceeds a Weibull-drawn break strain.

Mass scaling: for quasi-static tests (tensile, hanging load) the masses are scaled so
that the stiffest mode satisfies omega*dt ~ 0.5. XPBD then resolves the elastic force
from its multipliers (force = lambda / dt^2) with one iteration per substep.
Dynamic scenarios must use real masses and a small dt instead.
"""
from dataclasses import dataclass

import numpy as np
import warp as wp

from .geometry import RopeSpec

E3 = wp.constant(wp.vec3(0.0, 0.0, 1.0))


# ----------------------------------------------------------------------------- helpers

@wp.func
def closest_seg_seg(p1: wp.vec3, q1: wp.vec3, p2: wp.vec3, q2: wp.vec3):
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = wp.dot(d1, d1)
    e = wp.dot(d2, d2)
    f = wp.dot(d2, r)
    c = wp.dot(d1, r)
    b = wp.dot(d1, d2)
    denom = a * e - b * b
    s = float(0.0)
    if denom > 1.0e-12 * a * e:
        s = wp.clamp((b * f - c * e) / denom, 0.0, 1.0)
    t = (b * s + f) / e
    if t < 0.0:
        t = 0.0
        s = wp.clamp(-c / a, 0.0, 1.0)
    elif t > 1.0:
        t = 1.0
        s = wp.clamp((b - c) / a, 0.0, 1.0)
    return wp.vec2(s, t)


# ----------------------------------------------------------------------------- kernels

@wp.kernel
def advance_time(t: wp.array(dtype=float), dt: float):
    t[0] = t[0] + dt


@wp.kernel
def integrate_particles(x: wp.array(dtype=wp.vec3), v: wp.array(dtype=wp.vec3),
                        x_prev: wp.array(dtype=wp.vec3), w: wp.array(dtype=float),
                        flag: wp.array(dtype=int), x_rest: wp.array(dtype=wp.vec3),
                        gravity: wp.vec3, dt: float, damp: float,
                        t: wp.array(dtype=float), pull_speed: float, axis: wp.vec3):
    i = wp.tid()
    x_prev[i] = x[i]
    if flag[i] == 2:
        x[i] = x_rest[i] + axis * (pull_speed * t[0])
        return
    if w[i] == 0.0:
        return
    vi = v[i] * (1.0 - damp * dt) + gravity * dt
    v[i] = vi
    x[i] = x[i] + vi * dt


@wp.kernel
def integrate_rotations(q: wp.array(dtype=wp.quat), omega: wp.array(dtype=wp.vec3),
                        q_prev: wp.array(dtype=wp.quat), wq: wp.array(dtype=float),
                        dt: float, damp: float):
    s = wp.tid()
    q_prev[s] = q[s]
    if wq[s] == 0.0:
        return
    om = omega[s] * (1.0 - damp * dt)
    omega[s] = om
    qs = q[s]
    dq = wp.quat(om[0], om[1], om[2], 0.0) * qs
    q[s] = wp.normalize(qs + dq * (0.5 * dt))


@wp.kernel
def zero_vec3(a: wp.array(dtype=wp.vec3)):
    a[wp.tid()] = wp.vec3(0.0)


@wp.kernel
def solve_stretch(x: wp.array(dtype=wp.vec3), q: wp.array(dtype=wp.quat),
                  w: wp.array(dtype=float), wq: wp.array(dtype=float),
                  p0: wp.array(dtype=int), p1: wp.array(dtype=int),
                  rest_len: wp.array(dtype=float), parity: wp.array(dtype=int),
                  broken: wp.array(dtype=int), compliance: wp.array(dtype=float),
                  stiffening: float, lam: wp.array(dtype=wp.vec3), color: int, dt: float):
    s = wp.tid()
    if parity[s] != color or broken[s] != 0:
        return
    i0 = p0[s]
    i1 = p1[s]
    w0 = w[i0]
    w1 = w[i1]
    wqs = wq[s]
    L = rest_len[s]
    D = w0 + w1 + 4.0 * wqs * L * L
    if D == 0.0:
        return
    xa = x[i0]
    xb = x[i1]
    qs = q[s]
    d3 = wp.quat_rotate(qs, E3)
    C = xb - xa - d3 * L
    eps = wp.length(xb - xa) / L - 1.0
    alpha = compliance[s] / (1.0 + stiffening * eps * eps) / (dt * dt)
    dl = (-C - lam[s] * alpha) / (D + alpha)
    lam[s] = lam[s] + dl
    x[i0] = xa - dl * w0
    x[i1] = xb + dl * w1
    if wqs > 0.0:
        dq = wp.quat(dl[0], dl[1], dl[2], 0.0) * qs * wp.quat(0.0, 0.0, -1.0, 0.0)
        q[s] = wp.normalize(qs + dq * (-2.0 * wqs * L))


@wp.kernel
def solve_bend_twist(q: wp.array(dtype=wp.quat), wq: wp.array(dtype=float),
                     sa: wp.array(dtype=int), sb: wp.array(dtype=int),
                     parity: wp.array(dtype=int), broken: wp.array(dtype=int),
                     rest: wp.array(dtype=wp.quat), compliance: wp.array(dtype=wp.vec3),
                     lam: wp.array(dtype=wp.vec3), color: int, dt: float):
    k = wp.tid()
    if parity[k] != color:
        return
    a = sa[k]
    b = sb[k]
    if broken[a] != 0 or broken[b] != 0:
        return
    wa = wq[a]
    wb = wq[b]
    W = wa + wb
    if W == 0.0:
        return
    qa = q[a]
    qb = q[b]
    om = wp.quat_inverse(qa) * qb
    r = rest[k]
    om_m = om - r
    om_p = om + r
    om_s = om_m
    if wp.dot(om_p, om_p) < wp.dot(om_m, om_m):
        om_s = om_p
    c = compliance[k] / (dt * dt)
    lk = lam[k]
    dl = wp.vec3(
        (-om_s[0] - c[0] * lk[0]) / (W + c[0]),
        (-om_s[1] - c[1] * lk[1]) / (W + c[1]),
        (-om_s[2] - c[2] * lk[2]) / (W + c[2]),
    )
    lam[k] = lk + dl
    dq = wp.quat(dl[0], dl[1], dl[2], 0.0)
    q[a] = wp.normalize(qa - (qb * dq) * wa)
    q[b] = wp.normalize(qb + (qa * dq) * wb)


@wp.kernel
def compute_midpoints(x: wp.array(dtype=wp.vec3), p0: wp.array(dtype=int),
                      p1: wp.array(dtype=int), mid: wp.array(dtype=wp.vec3),
                      seg_len: wp.array(dtype=float)):
    s = wp.tid()
    a = x[p0[s]]
    b = x[p1[s]]
    mid[s] = (a + b) * 0.5
    seg_len[s] = wp.length(b - a)


@wp.kernel
def solve_contacts(grid: wp.uint64, x: wp.array(dtype=wp.vec3), x_prev: wp.array(dtype=wp.vec3),
                   w: wp.array(dtype=float), p0: wp.array(dtype=int), p1: wp.array(dtype=int),
                   fiber: wp.array(dtype=int), local: wp.array(dtype=int),
                   broken: wp.array(dtype=int), radius: wp.array(dtype=float),
                   mid: wp.array(dtype=wp.vec3), query_r: float, mu: float,
                   delta: wp.array(dtype=wp.vec3), count: wp.array(dtype=float),
                   n_contacts: wp.array(dtype=int)):
    i = wp.tid()
    if broken[i] != 0:
        return
    query = wp.hash_grid_query(grid, mid[i], query_r)
    j = int(0)
    while wp.hash_grid_query_next(query, j):
        if j <= i:
            continue
        if broken[j] != 0:
            continue
        if fiber[j] == fiber[i] and wp.abs(local[j] - local[i]) < 3:
            continue
        a0 = p0[i]
        a1 = p1[i]
        b0 = p0[j]
        b1 = p1[j]
        xa0 = x[a0]
        xa1 = x[a1]
        xb0 = x[b0]
        xb1 = x[b1]
        st = closest_seg_seg(xa0, xa1, xb0, xb1)
        s = st[0]
        t = st[1]
        pa = xa0 * (1.0 - s) + xa1 * s
        pb = xb0 * (1.0 - t) + xb1 * t
        diff = pa - pb
        dist = wp.length(diff)
        depth = radius[i] + radius[j] - dist
        if depth <= 0.0 or dist < 1.0e-12:
            continue
        n = diff / dist
        wa0 = w[a0] * (1.0 - s)
        wa1 = w[a1] * s
        wb0 = w[b0] * (1.0 - t)
        wb1 = w[b1] * t
        W = wa0 * (1.0 - s) + wa1 * s + wb0 * (1.0 - t) + wb1 * t
        if W == 0.0:
            continue
        # friction from the relative motion during this substep
        da = (xa0 - x_prev[a0]) * (1.0 - s) + (xa1 - x_prev[a1]) * s
        db = (xb0 - x_prev[b0]) * (1.0 - t) + (xb1 - x_prev[b1]) * t
        rel = da - db
        rel_t = rel - n * wp.dot(rel, n)
        lt = wp.length(rel_t)
        fric = rel_t
        if lt > mu * depth:
            fric = rel_t * (mu * depth / lt)
        corr = (n * depth - fric) / W
        wp.atomic_add(delta, a0, corr * wa0)
        wp.atomic_add(delta, a1, corr * wa1)
        wp.atomic_add(delta, b0, -corr * wb0)
        wp.atomic_add(delta, b1, -corr * wb1)
        wp.atomic_add(count, a0, 1.0)
        wp.atomic_add(count, a1, 1.0)
        wp.atomic_add(count, b0, 1.0)
        wp.atomic_add(count, b1, 1.0)
        wp.atomic_add(n_contacts, 0, 1)


@wp.kernel
def apply_deltas(x: wp.array(dtype=wp.vec3), delta: wp.array(dtype=wp.vec3),
                 count: wp.array(dtype=float)):
    i = wp.tid()
    c = count[i]
    if c > 0.0:
        x[i] = x[i] + delta[i] / c
    delta[i] = wp.vec3(0.0)
    count[i] = 0.0


@wp.kernel
def update_velocities(x: wp.array(dtype=wp.vec3), x_prev: wp.array(dtype=wp.vec3),
                      v: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), dt: float):
    i = wp.tid()
    if w[i] > 0.0:
        v[i] = (x[i] - x_prev[i]) / dt


@wp.kernel
def update_angular(q: wp.array(dtype=wp.quat), q_prev: wp.array(dtype=wp.quat),
                   omega: wp.array(dtype=wp.vec3), wq: wp.array(dtype=float), dt: float):
    s = wp.tid()
    if wq[s] == 0.0:
        return
    r = q[s] * wp.quat_inverse(q_prev[s])
    sign = 1.0
    if r[3] < 0.0:
        sign = -1.0
    omega[s] = wp.vec3(r[0], r[1], r[2]) * (2.0 * sign / dt)


@wp.kernel
def check_breaks(x: wp.array(dtype=wp.vec3), p0: wp.array(dtype=int), p1: wp.array(dtype=int),
                 rest_len: wp.array(dtype=float), break_strain: wp.array(dtype=float),
                 broken: wp.array(dtype=int), break_time: wp.array(dtype=float),
                 t: wp.array(dtype=float)):
    s = wp.tid()
    if broken[s] != 0:
        return
    eps = wp.length(x[p1[s]] - x[p0[s]]) / rest_len[s] - 1.0
    if eps > break_strain[s]:
        broken[s] = 1
        break_time[s] = t[0]


@wp.func
def elastic_force(xa: wp.vec3, xb: wp.vec3, qs: wp.quat, L: float, comp: float, stiffening: float):
    """Elastic force the segment exerts on its p0 end (= -force on p1), from the material law.

    Read from the strain rather than from the XPBD multipliers, which with one iteration
    per substep under-estimate the force by 1 / (1 + D / alpha~).
    """
    C = xb - xa - wp.quat_rotate(qs, E3) * L
    eps = wp.length(xb - xa) / L - 1.0
    k = (1.0 + stiffening * eps * eps) / comp
    return C * k


@wp.kernel
def clamp_force(x: wp.array(dtype=wp.vec3), q: wp.array(dtype=wp.quat),
                p0: wp.array(dtype=int), p1: wp.array(dtype=int), rest_len: wp.array(dtype=float),
                compliance: wp.array(dtype=float), stiffening: float,
                flag: wp.array(dtype=int), broken: wp.array(dtype=int), axis: wp.vec3,
                out: wp.array(dtype=float)):
    s = wp.tid()
    if broken[s] != 0:
        return
    if flag[p1[s]] == 2 and flag[p0[s]] != 2:
        f = elastic_force(x[p0[s]], x[p1[s]], q[s], rest_len[s], compliance[s], stiffening)
        wp.atomic_add(out, 0, wp.dot(f, axis))


@wp.kernel
def segment_tension(x: wp.array(dtype=wp.vec3), q: wp.array(dtype=wp.quat),
                    p0: wp.array(dtype=int), p1: wp.array(dtype=int), rest_len: wp.array(dtype=float),
                    compliance: wp.array(dtype=float), stiffening: float,
                    broken: wp.array(dtype=int), out: wp.array(dtype=float)):
    s = wp.tid()
    if broken[s] != 0:
        out[s] = 0.0
        return
    xa = x[p0[s]]
    xb = x[p1[s]]
    f = elastic_force(xa, xb, q[s], rest_len[s], compliance[s], stiffening)
    out[s] = wp.dot(f, wp.normalize(xb - xa))


# ----------------------------------------------------------------------------- host side

def _frame_to_quat(d1, d2, d3):
    """Rotation matrix with columns d1,d2,d3 -> quaternion (x, y, z, w)."""
    m = np.stack([d1, d2, d3], axis=1)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        return np.array([(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s])
    i = int(np.argmax([m[0, 0], m[1, 1], m[2, 2]]))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2
    q = np.zeros(4)
    q[i] = 0.25 * s
    q[j] = (m[j, i] + m[i, j]) / s
    q[k] = (m[k, i] + m[i, k]) / s
    q[3] = (m[k, j] - m[j, k]) / s
    return q


def _segment_frames(pts):
    """Parallel-transported frames along a polyline; returns quaternions per segment."""
    t = np.diff(pts, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    a = np.array([1.0, 0, 0]) if abs(t[0, 0]) < 0.9 else np.array([0, 1.0, 0])
    d1 = a - t[0] * a.dot(t[0])
    d1 /= np.linalg.norm(d1)
    qs = []
    for k in range(len(t)):
        if k > 0:
            d1 = d1 - t[k] * d1.dot(t[k])
            d1 /= np.linalg.norm(d1)
        d2 = np.cross(t[k], d1)
        q = _frame_to_quat(d1, d2, t[k])
        qs.append(q / np.linalg.norm(q))
    return np.array(qs)


def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz])


def _qconj(a):
    return np.array([-a[0], -a[1], -a[2], a[3]])


@dataclass
class SimConfig:
    dt: float = 5e-5
    omega_dt: float = 0.5        # target omega*dt of the stiffest mode after mass scaling
    damping: float = 0.0         # velocity damping rate (1/s); 0 = derived from omega
    gravity: tuple = (0.0, 0.0, 0.0)
    clamp_len: float = 3e-3      # length of rope held by each clamp
    seed: int = 0


class RopeSim:
    def __init__(self, spec: RopeSpec, cfg: SimConfig = SimConfig(), device="cuda:0"):
        self.spec, self.cfg, self.device = spec, cfg, device
        mat = spec.material
        rng = np.random.default_rng(cfg.seed)

        xs, p0, p1, fib, loc, par, L, rad, qs = [], [], [], [], [], [], [], [], []
        pa, pb, ppar, prest, pcomp = [], [], [], [], []
        flag, seg_mass, seg_r = [], [], []
        base = 0
        sbase = 0
        for f, (pts, r) in enumerate(zip(spec.fibers, spec.radii)):
            n = len(pts)
            xs.append(pts)
            for i, z in enumerate(pts[:, 2]):
                flag.append(1 if z <= cfg.clamp_len + 1e-9 else (2 if z >= spec.length - cfg.clamp_len - 1e-9 else 0))
            fq = _segment_frames(pts)
            A = np.pi * r * r
            for k in range(n - 1):
                p0.append(base + k)
                p1.append(base + k + 1)
                fib.append(f)
                loc.append(k)
                par.append(k % 2)
                l = float(np.linalg.norm(pts[k + 1] - pts[k]))
                L.append(l)
                rad.append(r)
                qs.append(fq[k])
                seg_mass.append(mat.density * A * l)
                seg_r.append(r)
            I_b = mat.E * np.pi * r ** 4 / 4
            J_t = mat.G * np.pi * r ** 4 / 2
            for k in range(n - 2):
                pa.append(sbase + k)
                pb.append(sbase + k + 1)
                ppar.append(k % 2)
                Lm = 0.5 * (L[sbase + k] + L[sbase + k + 1])
                rest = _qmul(_qconj(fq[k]), fq[k + 1])
                prest.append(rest)
                pcomp.append([Lm / (4 * I_b), Lm / (4 * I_b), Lm / (4 * J_t)])
            base += n
            sbase += n - 1

        x = np.concatenate(xs)
        flag = np.array(flag, dtype=np.int32)
        L = np.array(L)
        seg_mass = np.array(seg_mass)
        seg_r = np.array(seg_r)
        p0 = np.array(p0, dtype=np.int32)
        p1 = np.array(p1, dtype=np.int32)

        # particle masses: half of each adjacent segment
        m = np.zeros(len(x))
        np.add.at(m, p0, 0.5 * seg_mass)
        np.add.at(m, p1, 0.5 * seg_mass)

        # mass scaling so that the stiffest axial mode has omega*dt = omega_dt.
        # Tangent stiffness grows with (1 + 3 c eps^2) for strain-stiffening material.
        EA = mat.E * np.pi * seg_r ** 2
        k_max = EA / L * (1 + 3 * mat.stiffening * mat.break_strain ** 2)
        omega = np.sqrt(k_max / (0.5 * seg_mass)).max()
        scale = max(1.0, (omega * cfg.dt / cfg.omega_dt) ** 2)
        self.mass_scale = scale
        m *= scale
        I_seg = seg_mass * scale * (seg_r ** 2 / 4 + L ** 2 / 12)

        w = np.where(flag == 0, 1.0 / m, 0.0)
        clamped_seg = (flag[p0] != 0) & (flag[p1] != 0) & (flag[p0] == flag[p1])
        wq = np.where(clamped_seg, 0.0, 1.0 / (4 * I_seg))

        # break strains: Weibull per segment around the material mean
        from math import gamma
        lam_w = mat.break_strain / gamma(1 + 1 / mat.weibull_m)
        brk = lam_w * rng.weibull(mat.weibull_m, size=len(L))
        brk[clamped_seg] = 1e9  # no breaking inside the clamps

        self.omega_eff = cfg.omega_dt / cfg.dt
        damp = cfg.damping if cfg.damping > 0 else 0.02 * self.omega_eff

        d = device
        self.n_particles, self.n_segments, self.n_pairs = len(x), len(L), len(pa)
        self.x = wp.array(x, dtype=wp.vec3, device=d)
        self.x_rest = wp.array(x, dtype=wp.vec3, device=d)
        self.x_prev = wp.array(x, dtype=wp.vec3, device=d)
        self.v = wp.zeros(len(x), dtype=wp.vec3, device=d)
        self.w = wp.array(w, dtype=float, device=d)
        self.flag = wp.array(flag, dtype=int, device=d)
        self.q = wp.array(np.array(qs), dtype=wp.quat, device=d)
        self.q_prev = wp.array(np.array(qs), dtype=wp.quat, device=d)
        self.omega = wp.zeros(len(L), dtype=wp.vec3, device=d)
        self.wq = wp.array(wq, dtype=float, device=d)
        self.p0 = wp.array(p0, dtype=int, device=d)
        self.p1 = wp.array(p1, dtype=int, device=d)
        self.fiber = wp.array(np.array(fib, dtype=np.int32), dtype=int, device=d)
        self.local = wp.array(np.array(loc, dtype=np.int32), dtype=int, device=d)
        self.parity = wp.array(np.array(par, dtype=np.int32), dtype=int, device=d)
        self.rest_len = wp.array(L, dtype=float, device=d)
        self.radius = wp.array(np.array(rad), dtype=float, device=d)
        self.compliance = wp.array(L / EA, dtype=float, device=d)
        self.lam_s = wp.zeros(len(L), dtype=wp.vec3, device=d)
        self.pa = wp.array(np.array(pa, dtype=np.int32), dtype=int, device=d)
        self.pb = wp.array(np.array(pb, dtype=np.int32), dtype=int, device=d)
        self.ppar = wp.array(np.array(ppar, dtype=np.int32), dtype=int, device=d)
        self.prest = wp.array(np.array(prest), dtype=wp.quat, device=d)
        self.pcomp = wp.array(np.array(pcomp), dtype=wp.vec3, device=d)
        self.lam_b = wp.zeros(len(pa), dtype=wp.vec3, device=d)
        self.broken = wp.zeros(len(L), dtype=int, device=d)
        self.break_strain = wp.array(brk, dtype=float, device=d)
        self.break_time = wp.full(len(L), -1.0, dtype=float, device=d)
        self.mid = wp.zeros(len(L), dtype=wp.vec3, device=d)
        self.seg_len = wp.zeros(len(L), dtype=float, device=d)
        self.delta = wp.zeros(len(x), dtype=wp.vec3, device=d)
        self.count = wp.zeros(len(x), dtype=float, device=d)
        self.n_contacts = wp.zeros(1, dtype=int, device=d)
        self.t = wp.zeros(1, dtype=float, device=d)
        self.force = wp.zeros(1, dtype=float, device=d)
        self.tension = wp.zeros(len(L), dtype=float, device=d)
        self.grid = wp.HashGrid(64, 64, 64, device=d)

        self.r_max = float(np.max(rad))
        self.damp = damp
        self.gravity = wp.vec3(*cfg.gravity)
        self.mu = mat.friction
        self.stiffening = mat.stiffening
        self.pull_speed = 0.0
        self.axis = wp.vec3(0.0, 0.0, 1.0)
        self.np_p0, self.np_p1, self.np_flag = p0, p1, flag
        self.clamped_seg = clamped_seg

    # one substep
    def _substep(self, query_r):
        d, dt, ns, npt = self.device, self.cfg.dt, self.n_segments, self.n_particles
        wp.launch(advance_time, 1, inputs=[self.t, dt], device=d)
        wp.launch(integrate_particles, npt, inputs=[self.x, self.v, self.x_prev, self.w, self.flag, self.x_rest,
                                                    self.gravity, dt, self.damp, self.t, self.pull_speed, self.axis], device=d)
        wp.launch(integrate_rotations, ns, inputs=[self.q, self.omega, self.q_prev, self.wq, dt, self.damp], device=d)
        wp.launch(zero_vec3, ns, inputs=[self.lam_s], device=d)
        wp.launch(zero_vec3, self.n_pairs, inputs=[self.lam_b], device=d)
        for c in (0, 1):
            wp.launch(solve_stretch, ns, inputs=[self.x, self.q, self.w, self.wq, self.p0, self.p1, self.rest_len,
                                                 self.parity, self.broken, self.compliance, self.stiffening,
                                                 self.lam_s, c, dt], device=d)
        for c in (0, 1):
            wp.launch(solve_bend_twist, self.n_pairs, inputs=[self.q, self.wq, self.pa, self.pb, self.ppar, self.broken,
                                                              self.prest, self.pcomp, self.lam_b, c, dt], device=d)
        wp.launch(solve_contacts, ns, inputs=[self.grid.id, self.x, self.x_prev, self.w, self.p0, self.p1, self.fiber,
                                              self.local, self.broken, self.radius, self.mid, query_r, self.mu,
                                              self.delta, self.count, self.n_contacts], device=d)
        wp.launch(apply_deltas, npt, inputs=[self.x, self.delta, self.count], device=d)
        wp.launch(update_velocities, npt, inputs=[self.x, self.x_prev, self.v, self.w, dt], device=d)
        wp.launch(update_angular, ns, inputs=[self.q, self.q_prev, self.omega, self.wq, dt], device=d)
        wp.launch(check_breaks, ns, inputs=[self.x, self.p0, self.p1, self.rest_len, self.break_strain,
                                            self.broken, self.break_time, self.t], device=d)
        wp.launch(clamp_force, ns, inputs=[self.x, self.q, self.p0, self.p1, self.rest_len, self.compliance,
                                           self.stiffening, self.flag, self.broken, self.axis, self.force], device=d)

    def frame(self, substeps):
        """Advance `substeps` substeps; returns mean clamp force over them (N)."""
        d = self.device
        wp.launch(compute_midpoints, self.n_segments, inputs=[self.x, self.p0, self.p1, self.mid, self.seg_len], device=d)
        lmax = float(self.seg_len.numpy().max())
        query_r = lmax + 2.0 * self.r_max + 0.5 * self.r_max
        self.grid.build(self.mid, query_r)
        self.force.zero_()
        self.n_contacts.zero_()
        for _ in range(substeps):
            self._substep(query_r)
        wp.launch(segment_tension, self.n_segments, inputs=[self.x, self.q, self.p0, self.p1, self.rest_len,
                                                             self.compliance, self.stiffening, self.broken,
                                                             self.tension], device=d)
        return float(self.force.numpy()[0]) / substeps
