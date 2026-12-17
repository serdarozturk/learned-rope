"""Recorder for the training data: rope-level fields on material planes one diameter apart.

It stores what the rope does, not the inputs of a particular network: the shape and the
internal force and moment at every plane, and the load of every fiber between planes. The model
inputs (strain, curvature, history, neighbourhood averages, coarser segments) are derived from
these afterwards (`slab_strains`), so changing them does not mean simulating again.

Planes are material planes, normal to the rope at rest, at arc length s_j. Per plane j:
  X    crossing point of each fiber relative to c (m)
  c    centre (m), R  orientation (quaternion x y z w) of the rigid fit of the fiber crossing
       points to their rest pattern. Only fibers without a break anywhere count: a cut or
       broken fiber slides back from its gap for several diameters, and with it in the fit
       the slab at the gap read up to 4x the strain of the rope (shock cord)
  F    internal force (N) of the + side on the - side, world axes: the sum of the fibers'
       full stretch-shear forces. Fiber-fiber contact across the plane is not counted.
  M    internal moment about c (N m): fiber forces times their arms, plus the fibers' own
       bending and torsion
  T    tension of each fiber (N)
Per slab (between planes j and j + 1) and fiber:
  util    load of the fiber relative to its mean strength, largest value in the slab
          (`utilisation`); a break is this number reaching the random strength of the spot
  broken  1 if the fiber is broken there
  set     mean rest strain (plastic set and hysteresis slider)
"""
import numpy as np
import warp as wp

from .solver import diff, elastic_force


@wp.kernel
def add_segment_force(x: wp.array(dtype=wp.vec3d), q: wp.array(dtype=wp.quat), p0: wp.array(dtype=int),
                      p1: wp.array(dtype=int), rest_len: wp.array(dtype=float), compliance: wp.array(dtype=float),
                      stiffening: wp.array(dtype=float), eps_p: wp.array(dtype=float),
                      broken: wp.array(dtype=int), out: wp.array(dtype=wp.vec3)):
    s = wp.tid()
    if broken[s] == 0:
        out[s] = out[s] + elastic_force(diff(x[p1[s]], x[p0[s]]), q[s], rest_len[s], compliance[s], stiffening[s],
                                        eps_p[s])


@wp.kernel
def add_pair_moment(q: wp.array(dtype=wp.quat), sa: wp.array(dtype=int), sb: wp.array(dtype=int),
                    broken: wp.array(dtype=int), rest: wp.array(dtype=wp.quat), compliance: wp.array(dtype=wp.vec3),
                    out: wp.array(dtype=wp.vec3)):
    """Bending and torsion moment of each segment pair, world axes, half to each segment (an
    inner segment has two pairs). The constraint C = L * kappa / 2 with compliance L / (4 EI)
    gives the moment EI * kappa = C / (2 * compliance)."""
    k = wp.tid()
    a = sa[k]
    b = sb[k]
    if broken[a] != 0 or broken[b] != 0:
        return
    om = wp.quat_inverse(q[a]) * q[b]
    d = om - rest[k]
    dp = om + rest[k]
    if wp.dot(dp, dp) < wp.dot(d, d):
        d = -dp
    c = compliance[k]
    m = wp.quat_rotate(q[a], wp.vec3(d[0] / (2.0 * c[0]), d[1] / (2.0 * c[1]), d[2] / (2.0 * c[2])))
    wp.atomic_add(out, a, 0.5 * m)
    wp.atomic_add(out, b, 0.5 * m)


def _quat(R):
    """Rotation matrices (n, 3, 3) -> quaternions (n, 4), x y z w."""
    m = R
    q = np.empty((len(R), 4))
    K = np.zeros((len(R), 4, 4))   # symmetric matrix whose top eigenvector is the quaternion
    K[:, 0, 0] = m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2]
    K[:, 1, 1] = m[:, 1, 1] - m[:, 0, 0] - m[:, 2, 2]
    K[:, 2, 2] = m[:, 2, 2] - m[:, 0, 0] - m[:, 1, 1]
    K[:, 3, 3] = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    K[:, 0, 1] = K[:, 1, 0] = m[:, 0, 1] + m[:, 1, 0]
    K[:, 0, 2] = K[:, 2, 0] = m[:, 0, 2] + m[:, 2, 0]
    K[:, 1, 2] = K[:, 2, 1] = m[:, 1, 2] + m[:, 2, 1]
    K[:, 0, 3] = K[:, 3, 0] = m[:, 2, 1] - m[:, 1, 2]
    K[:, 1, 3] = K[:, 3, 1] = m[:, 0, 2] - m[:, 2, 0]
    K[:, 2, 3] = K[:, 3, 2] = m[:, 1, 0] - m[:, 0, 1]
    q[:] = np.linalg.eigh(K)[1][:, :, 3]
    return q * np.where(q[:, 3:] < 0, -1.0, 1.0)


def _matrix(q):
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


class SectionRecorder:
    SAMPLE = 5   # forces and moments are averaged over every 5th substep since the last record

    def __init__(self, sim, spacing):
        spec, cfg = sim.spec, sim.cfg
        self.sim = sim
        xr = sim.x_rest.numpy()
        z0, z1 = cfg.clamp_len + 1e-3, spec.length - cfg.clamp_len - 1e-3
        n = int(np.floor((z1 - z0) / spacing))
        mid = 0.5 * spec.length
        self.s = mid + (np.arange(n + 1) - 0.5 * n) * spacing
        self.fiber = sim.fiber.numpy()
        nf = int(self.fiber.max()) + 1
        p0, p1 = sim.np_p0, sim.np_p1
        za, zb = xr[p0, 2], xr[p1, 2]
        # every fiber runs monotonically along z, so it crosses each plane in one segment
        self.seg = np.empty((n + 1, nf), dtype=int)
        for f in range(nf):
            idx = np.where(self.fiber == f)[0]
            self.seg[:, f] = idx[np.clip(np.searchsorted(zb[idx], self.s), 0, len(idx) - 1)]
        self.frac = (self.s[:, None] - za[self.seg]) / (zb - za)[self.seg]
        self.Y = self._points(xr)
        self.Y[..., 2] = 0.0
        mass = np.array([np.pi * r ** 2 * a * m.density for r, a, m in zip(spec.radii, spec.area_scale, spec.materials)])
        self.weight = mass / mass.sum()
        slab = np.searchsorted(self.s, 0.5 * (za + zb)) - 1
        self.in_slab = np.where((slab >= 0) & (slab < n))[0]
        self.cell = slab[self.in_slab] * nf + self.fiber[self.in_slab]
        self.shape = (n, nf)
        self.f_sum = wp.zeros(sim.n_segments, dtype=wp.vec3, device=sim.device)
        self.m_sum = wp.zeros(sim.n_segments, dtype=wp.vec3, device=sim.device)
        self.count = 0
        mats = [spec.materials[f] for f in self.fiber]
        get = lambda k: np.array([getattr(m, k) for m in mats])
        self.stiff, self.bf, self.r = get("stiffening"), get("bend_factor"), sim.radius.numpy()
        # mean strength of a link of the strength correlation length, as in RopeSim
        ref, lc, wm, brk = get("ref_length"), get("strength_length"), get("weibull_m"), get("break_strain")
        self.brk = np.where(lc > 0, brk * (ref / np.maximum(lc, 1e-9)) ** (1.0 / wm), brk)
        y, t = get("yield_strain"), get("tangent_ratio")
        e = np.where((y > 0) & (self.brk > y), y + t * (self.brk - y), self.brk)
        self.s_ref = e * (1.0 + self.stiff * e ** 2)
        self.L0 = sim.rest_len.numpy().astype(np.float64)
        self.rec = {k: [] for k in ("X", "c", "R", "F", "M", "T", "util", "broken", "set")}

    def sample(self):
        s = self.sim
        wp.launch(add_segment_force, s.n_segments, inputs=[s.x, s.q, s.p0, s.p1, s.rest_len, s.compliance, s.stiffening,
                                                           s.eps_p, s.broken, self.f_sum], device=s.device)
        wp.launch(add_pair_moment, s.n_pairs, inputs=[s.q, s.pa, s.pb, s.broken, s.prest, s.pcomp, self.m_sum],
                  device=s.device)
        self.count += 1

    def _points(self, x):
        a, b = x[self.sim.np_p0[self.seg]], x[self.sim.np_p1[self.seg]]
        return a + self.frac[..., None] * (b - a)

    def utilisation(self, x, broken):
        """The solver's break test against the mean strength instead of the drawn one: elastic
        stress including the bending term for materials that have one, else total strain."""
        s = self.sim
        ln = np.linalg.norm(x[s.np_p1] - x[s.np_p0], axis=1)
        e = ln / (self.L0 * (1.0 + s.eps_p.numpy())) - 1.0 + self.bf * self.r * s.kappa.numpy()
        u = np.where(self.bf > 0, e * (1.0 + self.stiff * e * e) / self.s_ref, (ln / self.L0 - 1.0) / self.brk)
        return np.where(broken != 0, 0.0, np.maximum(u, 0.0))

    def record(self):
        """Store the state; returns the plane forces (n + 1, 3)."""
        s, n = self.sim, max(self.count, 1)
        x, broken = s.x.numpy(), s.broken.numpy()
        f, m = self.f_sum.numpy().astype(np.float64) / n, self.m_sum.numpy().astype(np.float64) / n
        self.f_sum.zero_()
        self.m_sum.zero_()
        self.count = 0
        X = self._points(x)
        # fibers for the fit: never broken; with fewer than three of those, intact at the plane; else all
        whole = np.bincount(self.fiber, broken, self.shape[1]) == 0
        use = np.tile(whole, (len(X), 1)) if whole.sum() >= 3 else broken[self.seg] == 0
        w = np.where(use.sum(1, keepdims=True) >= 3, self.weight * use, self.weight)
        w = w / w.sum(1, keepdims=True)
        mx, my = np.einsum("jf,jfk->jk", w, X), np.einsum("jf,jfk->jk", w, self.Y)
        H = np.einsum("jf,jfa,jfb->jab", w, X - mx[:, None], self.Y - my[:, None])
        U, _, Vt = np.linalg.svd(H)
        D = np.tile(np.eye(3), (len(H), 1, 1))
        D[:, 2, 2] = np.sign(np.linalg.det(U @ Vt))
        R = U @ D @ Vt
        c = mx - np.einsum("jab,jb->ja", R, my)
        ff = f[self.seg]
        F = ff.sum(1)
        M = np.cross(X - c[:, None], ff).sum(1) + m[self.seg].sum(1)
        util = np.zeros(self.shape[0] * self.shape[1])
        np.maximum.at(util, self.cell, self.utilisation(x, broken)[self.in_slab])
        brk = np.zeros(len(util), dtype=np.uint8)
        np.maximum.at(brk, self.cell, broken[self.in_slab].astype(np.uint8))
        eps_p = np.bincount(self.cell, s.eps_p.numpy()[self.in_slab], len(util)) / np.maximum(
            np.bincount(self.cell, minlength=len(util)), 1)
        for k, v, t in (("X", X - c[:, None], np.float32), ("c", c, np.float32), ("R", _quat(R), np.float32), ("F", F, np.float32), ("M", M, np.float32),
                        ("T", np.linalg.norm(ff, axis=2), np.float32), ("util", util.reshape(self.shape), np.float16),
                        ("broken", brk.reshape(self.shape), np.uint8), ("set", eps_p.reshape(self.shape), np.float16)):
            self.rec[k].append(v.astype(t))
        return F

    def arrays(self):
        return dict({k: np.array(v) for k, v in self.rec.items()}, s=self.s)


def wire_strain(c, X, use):
    """Mean axial strain of the fibers per slab: c (T, P, 3) plane centres, X (T, P, F, 3) fiber
    points relative to them, use (T, P - 1, F) the fibers to average. The arc of a fiber between
    two planes comes from its chord and its turning angle at both ends (circle through three
    points), as for the rope's own strain; the first record is the rest length."""
    P = c[:, :, None].astype(np.float64) + X.astype(np.float64)
    a = np.diff(P, axis=1)
    L = np.linalg.norm(a, axis=-1)
    u = a / np.maximum(L[..., None], 1e-12)
    beta = np.arccos(np.clip(np.sum(u[:, 1:] * u[:, :-1], -1), -1.0, 1.0))
    h = np.zeros_like(L)           # half the angle the chord subtends
    h[:, 1:] += 0.25 * beta
    h[:, :-1] += 0.25 * beta
    h[:, [0, -1]] *= 2.0
    arc = L * np.where(h > 1e-6, h / np.maximum(np.sin(h), 1e-12), 1.0)
    e = arc / arc[:1] - 1.0
    return np.sum(e * use, -1) / np.maximum(use.sum(-1), 1)


def slab_strains(run, merge=1):
    """Rope-level strains and conjugate loads from a recorded run, on slabs of `merge` planes.

    Returns eps (axial strain along the arc), kappa (frames, slabs, 2) and twist (1/m, in the
    rope's rest frame), N (tension along the rope, N), M (bending, rest frame, N m), Q (torque).
    """
    j = np.arange(0, len(run["s"]), merge)
    ds = np.diff(run["s"][j])
    c, R = run["c"][:, j].astype(np.float64), _matrix(run["R"][:, j].astype(np.float64))
    chord = np.linalg.norm(np.diff(c, axis=1), axis=2)
    tan = np.gradient(c, axis=1)
    tan /= np.linalg.norm(tan, axis=2, keepdims=True)
    # turn every section by the smallest rotation that makes its normal the centreline tangent:
    # the fiber pattern tilts in a bend because fibers slide, that tilt is not curvature
    n = R[..., 2]
    v = np.cross(n, tan)
    k = 1.0 / (1.0 + np.sum(n * tan, -1))
    V = np.zeros(R.shape)
    V[..., 0, 1], V[..., 0, 2], V[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    V -= np.swapaxes(V, -1, -2)
    A = np.eye(3) + V + (V @ V) * k[..., None, None]
    R = A @ R
    rel = np.swapaxes(R[:, :-1], -1, -2) @ R[:, 1:]
    cos = np.clip(0.5 * (np.trace(rel, axis1=-2, axis2=-1) - 1.0), -1.0, 1.0)
    th = np.arccos(cos)
    f = np.where(th > 1e-6, th / np.maximum(2.0 * np.sin(th), 1e-12), 0.5)
    om = np.stack([rel[..., 2, 1] - rel[..., 1, 2], rel[..., 0, 2] - rel[..., 2, 0],
                   rel[..., 1, 0] - rel[..., 0, 1]], -1) * f[..., None] / ds[None, :, None]
    half = 0.5 * np.hypot(om[..., 0], om[..., 1]) * ds
    arc = chord * np.where(half > 1e-6, half / np.maximum(np.sin(half), 1e-12), 1.0)
    F, M = run["F"][:, j].astype(np.float64), run["M"][:, j].astype(np.float64)
    Mb = np.einsum("tjba,tjb->tja", R, M)   # into the section frame
    mean = lambda a: 0.5 * (a[:, :-1] + a[:, 1:])
    return dict(eps=arc / ds - 1.0, kappa=om[..., :2], twist=om[..., 2], N=mean(np.sum(F * tan, -1)),
                M=mean(Mb[..., :2]), Q=mean(Mb[..., 2]), ds=ds, s=0.5 * (run["s"][j][1:] + run["s"][j][:-1]))
