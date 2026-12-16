"""Fiber-level rope solver: XPBD Cosserat rods (Kugelstadt & Schoemer 2016) on Warp.

Per fiber: particles (positions) and one orientation quaternion per segment.
Constraints, solved with red/black Gauss-Seidel along each fiber:
  * stretch/shear  C = (p1 - p0) - Lp * d3(q)      compliance Lp / (EA * g(e))
    Lp = L * (1 + plastic strain); g(e) = 1 + stiffening * e^2 (e = elastic strain)
  * bend/twist     Omega = conj(qa) * qb - Omega0  compliance L / (4 EI), L / (4 GJ)
  * fiber-fiber contact (capsules) with Coulomb friction, Jacobi + averaging.
    Contact radius shrinks with stretch: r0 * (1 + eps)^-poisson.
Materials are per fiber (see materials.py). After each substep plasticity is updated with
a 1D return mapping (linear hardening) and segments break when the total strain exceeds a
Weibull-drawn break strain (scaled per segment length, weakest-link).

Mass scaling: for quasi-static tests (tensile, hanging load) the masses are scaled so
that the stiffest mode satisfies omega*dt ~ 0.5. Forces are read from the material law,
not from the XPBD multipliers. Dynamic scenarios must use real masses and a small dt.

Positions are float64, everything else float32. With mass scaling (~1e5) a force of 1 N
moves a sheath particle by ~1e-8 m per substep, the float32 spacing at z ~ 0.1 m: small
forces were lost in rounding, more so at larger z, and the loose shock cord sheath crept
towards the upper clamp (notes, "Float32 positions"). Kernels take the difference of two
positions in float64 and go on in float32.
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


@wp.func
def diff(a: wp.vec3d, b: wp.vec3d):
    """a - b, subtracted in float64, as float32."""
    return wp.vec3(a - b)


@wp.func
def thinned_radius(a: wp.vec3, b: wp.vec3, L: float, r0: float, nu: float):
    stretch = wp.max(wp.length(b - a) / L, 0.2)
    return r0 * wp.pow(stretch, -nu)


# ----------------------------------------------------------------------------- kernels

@wp.kernel
def advance_time(t: wp.array(dtype=wp.float64), disp: wp.array(dtype=wp.float64), dt: float, pull_speed: float):
    t[0] = t[0] + wp.float64(dt)
    # clamp displacement is integrated so the pull direction can reverse (cyclic tests)
    disp[0] = disp[0] + wp.float64(pull_speed) * wp.float64(dt)


@wp.kernel
def integrate_particles(x: wp.array(dtype=wp.vec3d), v: wp.array(dtype=wp.vec3),
                        x_prev: wp.array(dtype=wp.vec3d), w: wp.array(dtype=float),
                        flag: wp.array(dtype=int), x_rest: wp.array(dtype=wp.vec3d),
                        gravity: wp.vec3, dt: float, damp: float,
                        disp: wp.array(dtype=wp.float64), pull_speed: float, axis: wp.vec3,
                        u_ref: wp.array(dtype=float), gauge: float, vref: wp.array(dtype=wp.vec3),
                        use_vref: int):
    i = wp.tid()
    x_prev[i] = x[i]
    if flag[i] == 2:
        if use_vref == 0:
            x[i] = x_rest[i] + wp.vec3d(axis) * disp[0]
        return   # else: driven by drive_wrap
    if w[i] == 0.0:
        return
    # Damp velocity relative to the homogeneous stretch of a pull test (v_ref = 0 otherwise),
    # so that mass-scaled fibers are not dragged by a viscous force proportional to the
    # scaled mass. Bend tests pass their own reference velocity field.
    v_ref = wp.vec3(0.0)
    if use_vref != 0:
        v_ref = vref[i]
    elif gauge > 0.0:
        # quasi-static displacement fraction: (z - z0) / gauge for a uniform rope, weighted
        # by the compliance along the rope with a stiffened termination
        v_ref = axis * (pull_speed * u_ref[i])
    vi = v_ref + (v[i] - v_ref) * (1.0 - damp * dt) + gravity * dt
    v[i] = vi
    x[i] = x[i] + wp.vec3d(vi * dt)


@wp.kernel
def shift_affine_velocity(v: wp.array(dtype=wp.vec3), w: wp.array(dtype=float),
                          u_ref: wp.array(dtype=float), axis: wp.vec3, dv: float):
    """Change the quasi-static stretch velocity of the free particles by dv (clamp speed
    change). With mass scaling, reversing the clamp alone would send a large inertial
    shock through the specimen."""
    i = wp.tid()
    if w[i] == 0.0:
        return
    v[i] = v[i] + axis * (dv * u_ref[i])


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
def solve_stretch(x: wp.array(dtype=wp.vec3d), q: wp.array(dtype=wp.quat),
                  w: wp.array(dtype=float), wq: wp.array(dtype=float),
                  p0: wp.array(dtype=int), p1: wp.array(dtype=int),
                  rest_len: wp.array(dtype=float), parity: wp.array(dtype=int),
                  broken: wp.array(dtype=int), compliance: wp.array(dtype=float),
                  stiffening: wp.array(dtype=float), eps_p: wp.array(dtype=float),
                  lam: wp.array(dtype=wp.vec3), color: int, dt: float):
    s = wp.tid()
    if parity[s] != color or broken[s] != 0:
        return
    i0 = p0[s]
    i1 = p1[s]
    w0 = w[i0]
    w1 = w[i1]
    wqs = wq[s]
    L = rest_len[s] * (1.0 + eps_p[s])
    D = w0 + w1 + 4.0 * wqs * L * L
    if D == 0.0:
        return
    xa = x[i0]
    xb = x[i1]
    qs = q[s]
    d3 = wp.quat_rotate(qs, E3)
    ab = diff(xb, xa)
    C = ab - d3 * L
    eps = wp.length(ab) / L - 1.0
    alpha = compliance[s] * (1.0 + eps_p[s]) / (1.0 + stiffening[s] * eps * eps) / (dt * dt)
    dl = (-C - lam[s] * alpha) / (D + alpha)
    lam[s] = lam[s] + dl
    x[i0] = xa - wp.vec3d(dl * w0)
    x[i1] = xb + wp.vec3d(dl * w1)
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
def compute_midpoints(x: wp.array(dtype=wp.vec3d), p0: wp.array(dtype=int),
                      p1: wp.array(dtype=int), broken: wp.array(dtype=int),
                      mid: wp.array(dtype=wp.vec3), seg_len: wp.array(dtype=float)):
    """seg_len sets the contact search radius. A broken segment has no contacts, and its
    length is the growing gap between the fiber ends: left in, it made every search wider
    after the first break (up to 9x slower frames)."""
    s = wp.tid()
    a = x[p0[s]]
    b = x[p1[s]]
    mid[s] = wp.vec3((a + b) * wp.float64(0.5))
    seg_len[s] = 0.0
    if broken[s] == 0:
        seg_len[s] = wp.length(diff(b, a))


@wp.kernel
def solve_contacts(grid: wp.uint64, x: wp.array(dtype=wp.vec3d), x_prev: wp.array(dtype=wp.vec3d),
                   w: wp.array(dtype=float), p0: wp.array(dtype=int), p1: wp.array(dtype=int),
                   fiber: wp.array(dtype=int), local: wp.array(dtype=int),
                   broken: wp.array(dtype=int), radius: wp.array(dtype=float),
                   rest_len: wp.array(dtype=float), poisson: wp.array(dtype=float),
                   mu_seg: wp.array(dtype=float),
                   mid: wp.array(dtype=wp.vec3), query_r: float,
                   delta: wp.array(dtype=wp.vec3), count: wp.array(dtype=float),
                   n_contacts: wp.array(dtype=int), dissip: wp.array(dtype=float), dt: float):
    i = wp.tid()
    if broken[i] != 0:
        return
    query = wp.hash_grid_query(grid, mid[i], query_r)
    o = x[p0[i]]   # local origin
    ri = thinned_radius(wp.vec3(0.0), diff(x[p1[i]], o), rest_len[i], radius[i], poisson[i])
    j = int(0)
    while wp.hash_grid_query_next(query, j):
        if j <= i:
            continue
        if broken[j] != 0:
            continue
        if fiber[j] == fiber[i]:
            # Self-contact only between parts of a fiber that are far apart along its length
            # (loops, knots): the arc gap between the two segments must exceed twice the
            # contact diameter, also when segments are shorter than the fiber is thick.
            dl = wp.abs(local[j] - local[i])
            gap = float(dl - 1) * 0.5 * (rest_len[i] + rest_len[j])
            if dl < 3 or gap < 2.0 * (radius[i] + radius[j]):
                continue
        a0 = p0[i]
        a1 = p1[i]
        b0 = p0[j]
        b1 = p1[j]
        xa0 = diff(x[a0], o)
        xa1 = diff(x[a1], o)
        xb0 = diff(x[b0], o)
        xb1 = diff(x[b1], o)
        st = closest_seg_seg(xa0, xa1, xb0, xb1)
        s = st[0]
        t = st[1]
        pa = xa0 * (1.0 - s) + xa1 * s
        pb = xb0 * (1.0 - t) + xb1 * t
        sep = pa - pb
        dist = wp.length(sep)
        rj = thinned_radius(xb0, xb1, rest_len[j], radius[j], poisson[j])
        depth = ri + rj - dist
        if depth <= 0.0 or dist < 1.0e-12:
            continue
        mu = 0.5 * (mu_seg[i] + mu_seg[j])
        n = sep / dist
        wa0 = w[a0] * (1.0 - s)
        wa1 = w[a1] * s
        wb0 = w[b0] * (1.0 - t)
        wb1 = w[b1] * t
        W = wa0 * (1.0 - s) + wa1 * s + wb0 * (1.0 - t) + wb1 * t
        if W == 0.0:
            continue
        # friction from the relative motion during this substep
        da = diff(x[a0], x_prev[a0]) * (1.0 - s) + diff(x[a1], x_prev[a1]) * s
        db = diff(x[b0], x_prev[b0]) * (1.0 - t) + diff(x[b1], x_prev[b1]) * t
        rel = da - db
        rel_t = rel - n * wp.dot(rel, n)
        lt = wp.length(rel_t)
        fric = rel_t
        if lt > mu * depth:
            fric = rel_t * (mu * depth / lt)
            # sliding: friction work = Coulomb force (mu * normal impulse increment of this
            # pass, F = dx / (W dt^2) with the same, possibly scaled, masses as the solve)
            # times the slip left after the correction (Jacobi averaging ignored)
            wp.atomic_add(dissip, 2, mu * depth / (W * dt * dt) * (lt - mu * depth))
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


@wp.func
def wrap_map(xr: wp.vec3, phi: float, zm: float, Rc: float, cy: float):
    """Ideal position of the rest-state material point xr when the straight rope (axis z,
    through x = y = 0) is wrapped around a pin (axis x, centre y = cy, z = zm) by phi on
    each side: centreline arc length is kept, cross-sections stay rigid and normal to the
    centreline. Points within arc Rc * phi of the middle lie on the pin, the rest on
    straight legs leaving it tangentially."""
    side = float(1.0)
    if xr[2] < zm:
        side = -1.0
    s = wp.abs(xr[2] - zm)
    r = Rc + xr[1]
    Y = float(0.0)
    Z = float(0.0)
    if s <= Rc * phi:
        th = s / Rc
        Y = r * wp.cos(th)
        Z = side * r * wp.sin(th)
    else:
        a = s - Rc * phi
        Y = r * wp.cos(phi) - a * wp.sin(phi)
        Z = side * (r * wp.sin(phi) + a * wp.cos(phi))
    return wp.vec3(xr[0], cy + Y, zm + Z)


@wp.kernel
def drive_wrap(x: wp.array(dtype=wp.vec3d), x_rest: wp.array(dtype=wp.vec3d),
               flag: wp.array(dtype=int), vref: wp.array(dtype=wp.vec3),
               phi: float, phi_next: float, dt: float, zm: float, Rc: float, cy: float,
               pin_v: float, s_arc: float, s_end: float, pulling: int):
    """Bend test kinematics. Wrap phase: clamps follow wrap_map(phi); the reference velocity
    for damping is the ideal wrapping motion. Pull phase (pulling = 1, phi = pi/2, clamps
    fixed): the pin moves +y at pin_v; reference velocity pin_v on the pin, falling
    linearly to 0 at the clamps."""
    i = wp.tid()
    xr = wp.vec3(x_rest[i])
    p = wrap_map(xr, phi, zm, Rc, cy)
    if flag[i] != 0:
        x[i] = wp.vec3d(p)
    if pulling == 0:
        vref[i] = (wrap_map(xr, phi_next, zm, Rc, cy) - p) / dt
    else:
        s = wp.abs(xr[2] - zm)
        u = wp.clamp((s_end - s) / (s_end - s_arc), 0.0, 1.0)
        vref[i] = wp.vec3(0.0, pin_v * u, 0.0)


@wp.kernel
def drive_clamp_quats(q: wp.array(dtype=wp.quat), q_rest: wp.array(dtype=wp.quat),
                      clamped: wp.array(dtype=int), side: wp.array(dtype=float), phi: float):
    s = wp.tid()
    if clamped[s] != 0:
        q[s] = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), side[s] * phi) * q_rest[s]


@wp.kernel
def solve_pin(x: wp.array(dtype=wp.vec3d), x_prev: wp.array(dtype=wp.vec3d),
              w: wp.array(dtype=float), p0: wp.array(dtype=int), p1: wp.array(dtype=int),
              broken: wp.array(dtype=int), radius: wp.array(dtype=float),
              rest_len: wp.array(dtype=float), poisson: wp.array(dtype=float),
              centre: wp.vec3, R: float, mu: float, pin_dx: wp.vec3,
              delta: wp.array(dtype=wp.vec3), count: wp.array(dtype=float),
              pin_force: wp.array(dtype=wp.vec3), dissip: wp.array(dtype=float), dt: float):
    """Rigid pin (cylinder along x) against fiber capsules, Coulomb friction relative to the
    pin's motion. Accumulates the force on the pin (scaled-mass impulses / dt^2)."""
    i = wp.tid()
    if broken[i] != 0:
        return
    a0 = p0[i]
    a1 = p1[i]
    xa0 = diff(x[a0], wp.vec3d(centre))
    xa1 = diff(x[a1], wp.vec3d(centre))
    ax = wp.vec3(1.0, 0.0, 0.0)
    st = closest_seg_seg(xa0, xa1, -ax, ax)
    s = st[0]
    pa = xa0 * (1.0 - s) + xa1 * s
    pb = ax * (2.0 * st[1] - 1.0)
    sep = pa - pb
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
    da = diff(x[a0], x_prev[a0]) * (1.0 - s) + diff(x[a1], x_prev[a1]) * s
    rel = da - pin_dx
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
    wp.atomic_add(pin_force, 0, -corr / (dt * dt))


@wp.kernel
def apply_deltas(x: wp.array(dtype=wp.vec3d), delta: wp.array(dtype=wp.vec3),
                 count: wp.array(dtype=float)):
    i = wp.tid()
    c = count[i]
    if c > 0.0:
        x[i] = x[i] + wp.vec3d(delta[i] / c)
    delta[i] = wp.vec3(0.0)
    count[i] = 0.0


@wp.kernel
def update_velocities(x: wp.array(dtype=wp.vec3d), x_prev: wp.array(dtype=wp.vec3d),
                      v: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), dt: float):
    i = wp.tid()
    if w[i] > 0.0:
        v[i] = diff(x[i], x_prev[i]) / dt


@wp.kernel
def relative_damping(x: wp.array(dtype=wp.vec3d), x_prev: wp.array(dtype=wp.vec3d),
                     w: wp.array(dtype=float), p0: wp.array(dtype=int), p1: wp.array(dtype=int),
                     broken: wp.array(dtype=int), gamma: float, dt: float,
                     dv: wp.array(dtype=wp.vec3)):
    """Internal (momentum-conserving) damping: each segment removes a fraction gamma of the
    relative velocity of its two ends. Unlike damping towards a reference velocity field it
    exerts no net force, so it cannot carry load past a cut or into the grips."""
    s = wp.tid()
    if broken[s] != 0:
        return
    a = p0[s]
    b = p1[s]
    wa = w[a]
    wb = w[b]
    if wa + wb == 0.0:
        return
    rel = (diff(x[b], x_prev[b]) - diff(x[a], x_prev[a])) / dt
    j = rel * (gamma / (wa + wb))
    wp.atomic_add(dv, a, j * wa)
    wp.atomic_sub(dv, b, j * wb)


@wp.kernel
def apply_dv(v: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), dv: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    if w[i] > 0.0:
        v[i] = v[i] + dv[i]
    dv[i] = wp.vec3(0.0)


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
def plasticity_and_breaks(x: wp.array(dtype=wp.vec3d), p0: wp.array(dtype=int), p1: wp.array(dtype=int),
                          rest_len: wp.array(dtype=float), yield_strain: wp.array(dtype=float),
                          hardening: wp.array(dtype=float), eps_set: wp.array(dtype=float),
                          slip_frac: wp.array(dtype=float), slip_strain: wp.array(dtype=float),
                          eps_slip: wp.array(dtype=float), eps_p: wp.array(dtype=float),
                          break_strain: wp.array(dtype=float),
                          broken: wp.array(dtype=int), break_time: wp.array(dtype=float),
                          t: wp.array(dtype=wp.float64), compliance: wp.array(dtype=float),
                          stiffening: wp.array(dtype=float), dissip: wp.array(dtype=float),
                          kappa: wp.array(dtype=float), radius: wp.array(dtype=float),
                          bend_factor: wp.array(dtype=float), s_break: wp.array(dtype=float)):
    s = wp.tid()
    if broken[s] != 0:
        return
    L0 = rest_len[s]
    ln = wp.length(diff(x[p1[s]], x[p0[s]]))
    eps = ln / L0 - 1.0
    y = yield_strain[s]
    ep = eps_set[s]
    ep_old = ep
    # axial stiffness of the combined spring (N/m), as in elastic_force
    ec = ln / (L0 * (1.0 + eps_p[s])) - 1.0
    k = (1.0 + stiffening[s] * ec * ec) / (compliance[s] * (1.0 + eps_p[s]))
    if y > 0.0:
        # main branch: 1D return mapping, linear hardening: elastic strain e <= y + h * eps_set
        h = hardening[s]
        e = (1.0 + eps) / (1.0 + ep) - 1.0
        f = e - y - h * ep
        if f > 0.0:
            ep = ep + f / (1.0 + h)
            eps_set[s] = ep
    phi = slip_frac[s]
    # dissipated work = branch force x shift of its rest length (exact for the return maps)
    if ep != ep_old:
        wp.atomic_add(dissip, 0, wp.abs((1.0 - phi) * k * (ln - L0 * (1.0 + ep)) * L0 * (ep - ep_old)))
    es = 0.0
    if phi > 0.0:
        # Jenkins branch: its elastic strain is limited to +-slip_strain, beyond that it slips
        es = eps_slip[s]
        es_old = es
        ys = slip_strain[s]
        ef = (1.0 + eps) / (1.0 + es) - 1.0
        if ef > ys:
            es = (1.0 + eps) / (1.0 + ys) - 1.0
        elif ef < -ys:
            es = (1.0 + eps) / (1.0 - ys) - 1.0
        eps_slip[s] = es
        if es != es_old:
            wp.atomic_add(dissip, 1, wp.abs(phi * k * (ln - L0 * (1.0 + es)) * L0 * (es - es_old)))
    # two parallel linear springs = one spring with the stiffness-weighted rest strain;
    # eps_p is that effective rest strain, used by the stretch constraint and force readout
    eps_p[s] = (1.0 - phi) * ep + phi * es
    brk = int(0)
    if eps > break_strain[s]:
        brk = 1
    bf = bend_factor[s]
    if bf > 0.0:
        # stress criterion (in units of E): axial stress + surface bending stress reaches the
        # segment's break stress. Without bending this is the same as the strain criterion
        # on monotonic loading; in strain units the flat post-yield curve of steel made the
        # bending term act as a switch (no effect, or breaking while being wrapped).
        # surface elastic strain = axial elastic strain + bend_factor * r * kappa, through the
        # (strain-stiffening) elastic law
        ecn = ln / (L0 * (1.0 + eps_p[s])) - 1.0 + bf * radius[s] * kappa[s]
        if ecn * (1.0 + stiffening[s] * ecn * ecn) > s_break[s]:
            brk = 1
    if brk != 0:
        broken[s] = 1
        break_time[s] = wp.float32(t[0])


@wp.kernel
def segment_curvature(q: wp.array(dtype=wp.quat), sa: wp.array(dtype=int), sb: wp.array(dtype=int),
                      broken: wp.array(dtype=int), rest: wp.array(dtype=wp.quat),
                      pair_len: wp.array(dtype=float), kappa: wp.array(dtype=float)):
    """Magnitude of the bending-curvature change (1/m) at each pair of segments, from the
    Darboux quaternion (conj(qa) qb ~ (L/2) kappa); each segment keeps the larger of its two
    pairs (kappa must be zeroed before). The change also counts a helical fiber straightening
    under straight tension, so the break strains of materials with a bend factor are refitted
    with it on (phase 2a). Counting only an increase of curvature was tried: it still cost
    7 % of the straight break of the nylon rope and fitted the D/d curves worse."""
    k = wp.tid()
    a = sa[k]
    b = sb[k]
    if broken[a] != 0 or broken[b] != 0:
        return
    om = wp.quat_inverse(q[a]) * q[b]
    r = rest[k]
    om_m = om - r
    om_p = om + r
    om_s = om_m
    if wp.dot(om_p, om_p) < wp.dot(om_m, om_m):
        om_s = om_p
    kb = 2.0 * wp.sqrt(om_s[0] * om_s[0] + om_s[1] * om_s[1]) / pair_len[k]
    wp.atomic_max(kappa, a, kb)
    wp.atomic_max(kappa, b, kb)


@wp.kernel
def zero_float(a: wp.array(dtype=float)):
    a[wp.tid()] = 0.0


@wp.func
def elastic_force(ab: wp.vec3, qs: wp.quat, L0: float, comp: float,
                  stiffening: float, ep: float):
    """ab = x1 - x0. Elastic force the segment exerts on its p0 end (= -force on p1), from the material law.

    Read from the strain rather than from the XPBD multipliers, which with one iteration
    per substep under-estimate the force by 1 / (1 + D / alpha~).
    """
    L = L0 * (1.0 + ep)
    C = ab - wp.quat_rotate(qs, E3) * L
    e = wp.length(ab) / L - 1.0
    k = (1.0 + stiffening * e * e) / (comp * (1.0 + ep))
    return C * k


@wp.kernel
def clamp_force(x: wp.array(dtype=wp.vec3d), q: wp.array(dtype=wp.quat),
                p0: wp.array(dtype=int), p1: wp.array(dtype=int), rest_len: wp.array(dtype=float),
                compliance: wp.array(dtype=float), stiffening: wp.array(dtype=float),
                eps_p: wp.array(dtype=float),
                flag: wp.array(dtype=int), broken: wp.array(dtype=int), axis: wp.vec3,
                out: wp.array(dtype=float)):
    s = wp.tid()
    if broken[s] != 0:
        return
    if flag[p1[s]] == 2 and flag[p0[s]] != 2:
        f = elastic_force(diff(x[p1[s]], x[p0[s]]), q[s], rest_len[s], compliance[s], stiffening[s], eps_p[s])
        wp.atomic_add(out, 0, wp.dot(f, axis))


@wp.kernel
def segment_tension(x: wp.array(dtype=wp.vec3d), q: wp.array(dtype=wp.quat),
                    p0: wp.array(dtype=int), p1: wp.array(dtype=int), rest_len: wp.array(dtype=float),
                    compliance: wp.array(dtype=float), stiffening: wp.array(dtype=float),
                    eps_p: wp.array(dtype=float),
                    broken: wp.array(dtype=int), out: wp.array(dtype=float)):
    s = wp.tid()
    if broken[s] != 0:
        out[s] = 0.0
        return
    ab = diff(x[p1[s]], x[p0[s]])
    f = elastic_force(ab, q[s], rest_len[s], compliance[s], stiffening[s], eps_p[s])
    out[s] = wp.dot(f, wp.normalize(ab))


@wp.kernel
def segment_axial(x: wp.array(dtype=wp.vec3d), q: wp.array(dtype=wp.quat),
                  p0: wp.array(dtype=int), p1: wp.array(dtype=int), rest_len: wp.array(dtype=float),
                  compliance: wp.array(dtype=float), stiffening: wp.array(dtype=float),
                  eps_p: wp.array(dtype=float),
                  broken: wp.array(dtype=int), axis: wp.vec3, out: wp.array(dtype=float)):
    """Axial component of the full stretch-shear force of each segment (on its p0 end).
    Unlike `tension` it keeps the shear part (force not along the segment when the frame's
    director is tilted against it), which carries load in braids."""
    s = wp.tid()
    if broken[s] != 0:
        out[s] = 0.0
        return
    f = elastic_force(diff(x[p1[s]], x[p0[s]]), q[s], rest_len[s], compliance[s], stiffening[s], eps_p[s])
    out[s] = wp.dot(f, axis)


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
    grip_len: float = 0.0        # protected (unbreakable) length next to each clamp (m)
    abs_damp_scale: float = 1.0  # fraction of the damping towards the reference velocity field
    rel_damp: float = 0.0        # internal damping: fraction of segment relative velocity / substep
    iterations: int = 1          # constraint iterations per substep
    seed: int = 0


class RopeSim:
    def __init__(self, spec: RopeSpec, cfg: SimConfig = SimConfig(), device="cuda:0"):
        self.spec, self.cfg, self.device = spec, cfg, device
        rng = np.random.default_rng(cfg.seed)

        xs, p0, p1, fib, loc, par, L, rad, qs = [], [], [], [], [], [], [], [], []
        pa, pb, ppar, prest, pcomp, plen = [], [], [], [], [], []
        flag, seg_mass, seg_mat = [], [], []
        base = 0
        sbase = 0
        mats = list(dict.fromkeys(spec.materials))   # unique, in order
        seg_area = []
        for f, (pts, r, mat, ascale) in enumerate(zip(spec.fibers, spec.radii, spec.materials, spec.area_scale)):
            n = len(pts)
            xs.append(pts)
            for z in pts[:, 2]:
                flag.append(1 if z <= cfg.clamp_len + 1e-9 else (2 if z >= spec.length - cfg.clamp_len - 1e-9 else 0))
            fq = _segment_frames(pts)
            A = np.pi * r * r * ascale   # load-bearing area (contact still uses radius r)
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
                seg_area.append(A)
                seg_mat.append(mats.index(mat))
            I_b = mat.E * np.pi * r ** 4 / 4 * ascale
            J_t = mat.G * np.pi * r ** 4 / 2 * ascale
            for k in range(n - 2):
                pa.append(sbase + k)
                pb.append(sbase + k + 1)
                ppar.append(k % 2)
                Lm = 0.5 * (L[sbase + k] + L[sbase + k + 1])
                plen.append(Lm)
                prest.append(_qmul(_qconj(fq[k]), fq[k + 1]))
                pcomp.append([Lm / (4 * I_b), Lm / (4 * I_b), Lm / (4 * J_t)])
            base += n
            sbase += n - 1

        x = np.concatenate(xs)
        flag = np.array(flag, dtype=np.int32)
        L = np.array(L)
        seg_mass = np.array(seg_mass)
        seg_r = np.array(rad)
        seg_mat = np.array(seg_mat)
        p0 = np.array(p0, dtype=np.int32)
        p1 = np.array(p1, dtype=np.int32)

        def per_seg(attr):
            return np.array([getattr(m, attr) for m in mats], dtype=np.float64)[seg_mat]

        E, stiff, brk_mean, wm = per_seg("E"), per_seg("stiffening"), per_seg("break_strain"), per_seg("weibull_m")
        ref_len = per_seg("ref_length")
        hard = np.array([m.hardening for m in mats])[seg_mat]

        # Selective mass scaling: each segment is made just heavy enough that its own axial
        # mode has omega*dt = omega_dt (tangent stiffness grows with (1 + 3 c eps^2) for
        # strain-stiffening material). A single global factor set by the stiffest fiber
        # (e.g. a polyester sheath) would make soft fibers (rubber) so heavy that their wave
        # speed drops below the pull speed and the strain piles up at the clamp.
        EA = E * np.array(seg_area)
        k_max = EA / L * (1 + 3 * stiff * brk_mean ** 2)
        omega_s = np.sqrt(k_max / (0.5 * seg_mass))
        seg_scale = np.maximum(1.0, (omega_s * cfg.dt / cfg.omega_dt) ** 2)
        self.mass_scale = float(seg_scale.max())
        self.seg_mass_scale = seg_scale
        # axial wave speed with the scaled masses (small-strain stiffness)
        self.min_wave_speed = float(np.min(L * np.sqrt(EA / L / (seg_mass * seg_scale))))
        m = np.zeros(len(x))
        np.add.at(m, p0, 0.5 * seg_mass * seg_scale)
        np.add.at(m, p1, 0.5 * seg_mass * seg_scale)
        I_seg = seg_mass * seg_scale * (seg_r ** 2 / 4 + L ** 2 / 12)

        w = np.where(flag == 0, 1.0 / m, 0.0)
        clamped_seg = (flag[p0] != 0) & (flag[p1] != 0) & (flag[p0] == flag[p1])
        wq = np.where(clamped_seg, 0.0, 1.0 / (4 * I_seg))

        # Weibull break strains with the weakest-link size effect: a fiber of ref_length has
        # mean break strain brk_mean, a segment of length L has scale * (ref_length / L)^(1/m).
        from math import gamma
        g = np.array([gamma(1 + 1 / v) for v in wm])
        scale_w = brk_mean / g * (ref_len / L) ** (1 / wm)
        brk = scale_w * rng.weibull(1.0, size=len(L)) ** (1 / wm)
        # correlated strength: one draw per link of strength_length along each fiber
        lc = per_seg("strength_length")
        if np.any(lc > 0):
            fib_a, loc_a = np.asarray(fib), np.asarray(loc)
            for f in np.unique(fib_a):
                segs = np.where(fib_a == f)[0]
                segs = segs[np.argsort(loc_a[segs])]
                l = lc[segs[0]]
                if l <= 0:
                    continue
                s = np.cumsum(L[segs]) - 0.5 * L[segs] + rng.uniform(0.0, l)
                link = np.floor(s / l).astype(int)
                draw = rng.weibull(1.0, size=link.max() + 1) ** (1 / wm[segs[0]])
                brk[segs] = brk_mean[segs] / g[segs] * (ref_len[segs] / l) ** (1 / wm[segs]) * draw[link]
        brk[clamped_seg] = 1e9  # no breaking inside the clamps
        # Protected ends ("tabs"): no breaking within grip_len of a clamp. A rigid clamp holds
        # every fiber in its helical position and concentrates strain at its edge; a real
        # termination (splice, capstan) is far gentler. Termination strength itself belongs
        # to the knot/splice phase, the material model needs the free-length behaviour.
        protected = clamped_seg.copy()
        if cfg.grip_len > 0:
            zm_rest = 0.5 * (x[p0, 2] + x[p1, 2])
            protected |= (zm_rest < cfg.clamp_len + cfg.grip_len) | (zm_rest > spec.length - cfg.clamp_len - cfg.grip_len)
            brk[protected] = 1e9

        self.omega_eff = cfg.omega_dt / cfg.dt
        damp = cfg.damping if cfg.damping > 0 else 0.02 * self.omega_eff
        damp *= cfg.abs_damp_scale

        d = device
        f32 = lambda a: wp.array(np.asarray(a, dtype=np.float64), dtype=float, device=d)
        i32 = lambda a: wp.array(np.asarray(a, dtype=np.int32), dtype=int, device=d)
        self.n_particles, self.n_segments, self.n_pairs = len(x), len(L), len(pa)
        self.x = wp.array(x, dtype=wp.vec3d, device=d)
        self.x_rest = wp.array(x, dtype=wp.vec3d, device=d)
        self.x_prev = wp.array(x, dtype=wp.vec3d, device=d)
        self.v = wp.zeros(len(x), dtype=wp.vec3, device=d)
        self.w = f32(w)
        self.flag = i32(flag)
        self.q = wp.array(np.array(qs), dtype=wp.quat, device=d)
        self.q_prev = wp.array(np.array(qs), dtype=wp.quat, device=d)
        self.omega = wp.zeros(len(L), dtype=wp.vec3, device=d)
        self.wq = f32(wq)
        self.p0, self.p1 = i32(p0), i32(p1)
        self.fiber, self.local, self.parity = i32(fib), i32(loc), i32(par)
        self.rest_len = f32(L)
        self.radius = f32(rad)
        self.compliance = f32(L / EA)
        self.stiffening = f32(stiff)
        self.yield_strain = f32(per_seg("yield_strain"))
        self.hardening = f32(hard)
        self.poisson = f32(per_seg("poisson"))
        self.mu = f32(per_seg("friction"))
        self.eps_p = wp.zeros(len(L), dtype=float, device=d)     # effective rest strain
        self.eps_set = wp.zeros(len(L), dtype=float, device=d)   # plastic set of the main branch
        self.eps_slip = wp.zeros(len(L), dtype=float, device=d)  # slip of the hysteresis branch
        self.slip_frac = f32(per_seg("slip_fraction"))
        self.slip_strain = f32(per_seg("slip_strain"))
        self.lam_s =wp.zeros(len(L), dtype=wp.vec3, device=d)
        self.pa, self.pb, self.ppar = i32(pa), i32(pb), i32(ppar)
        self.prest = wp.array(np.array(prest), dtype=wp.quat, device=d)
        self.pcomp = wp.array(np.array(pcomp), dtype=wp.vec3, device=d)
        self.lam_b = wp.zeros(len(pa), dtype=wp.vec3, device=d)
        self.pair_len = f32(plen)
        self.kappa = wp.zeros(len(L), dtype=float, device=d)
        self.bend_factor = f32(per_seg("bend_factor"))
        # break stress of each segment (units of E) from its break strain and the monotonic law
        y, tr, stf = per_seg("yield_strain"), per_seg("tangent_ratio"), stiff
        b_ = np.minimum(brk, 10.0)
        e_el = np.where((y > 0) & (b_ > y), y + tr * (b_ - y), b_)
        self.s_break = f32(np.where(protected, 1e9, e_el * (1 + stf * e_el ** 2)))
        self.use_bend = bool(np.any(per_seg("bend_factor") > 0))
        self.broken = wp.zeros(len(L), dtype=int, device=d)
        self.break_strain = f32(brk)
        self.break_time = wp.full(len(L), -1.0, dtype=float, device=d)
        self.mid = wp.zeros(len(L), dtype=wp.vec3, device=d)
        self.seg_len = wp.zeros(len(L), dtype=float, device=d)
        self.delta = wp.zeros(len(x), dtype=wp.vec3, device=d)
        self.count = wp.zeros(len(x), dtype=float, device=d)
        self.n_contacts = wp.zeros(1, dtype=int, device=d)
        self.t = wp.zeros(1, dtype=wp.float64, device=d)
        self.disp = wp.zeros(1, dtype=wp.float64, device=d)   # clamp displacement along axis (m)
        self.force = wp.zeros(1, dtype=float, device=d)
        self.tension = wp.zeros(len(L), dtype=float, device=d)
        self.axial = wp.zeros(len(L), dtype=float, device=d)   # segment_axial, end of frame
        # dissipated work (J) since the last frame: [plastic set, hysteresis slider, fiber-fiber
        # friction]; frame() moves it into the float64 running total dissip_total
        self.dissip = wp.zeros(3, dtype=float, device=d)
        self.dissip_total = np.zeros(3)
        self.grid = wp.HashGrid(64, 64, 64, device=d)

        self.dv = wp.zeros(len(x), dtype=wp.vec3, device=d)  # relative damping impulses
        # quasi-static axial displacement fraction of each particle in a pull test
        # (0 at the bottom clamp, 1 at the top)
        cl = cfg.clamp_len
        self.u_ref = f32(np.clip((x[:, 2] - cl) / (spec.length - 2 * cl), 0.0, 1.0))

        self.r_max = float(np.max(rad))
        self.damp = damp
        self.gravity = wp.vec3(*cfg.gravity)
        self.pull_speed = 0.0
        self.pull_gauge = 0.0   # > 0: damping relative to the homogeneous pull (tensile tests)
        self.axis = wp.vec3(0.0, 0.0, 1.0)
        self.np_p0, self.np_p1, self.np_flag = p0, p1, flag
        self.clamped_seg = clamped_seg
        self.seg_material = seg_mat
        self.material_names = [m.name for m in mats]
        self.vref = wp.zeros(len(x), dtype=wp.vec3, device=d)
        self.use_vref = 0
        self.bend = None   # bend-over-pin test state, see setup_bend()
        self.pin_force = wp.zeros(1, dtype=wp.vec3, device=d)

    # ------------------------------------------------------------------ bend over a pin
    def setup_bend(self, pin_radius, mu_pin, gap=0.0):
        """Prepare a bend test: a rigid pin (axis x) touching the rope's underside at mid
        length. wrap_step() then wraps the rope 90 deg per side around it by turning the
        clamps (U shape, legs along -y); pull_step() moves the pin +y with the clamps fixed."""
        R_rope = 0.5 * self.spec.diameter()
        Rc = pin_radius + R_rope + gap
        zm = 0.5 * self.spec.length
        q0 = self.q.numpy()
        xr = self.x_rest.numpy()
        mid_z = 0.5 * (xr[self.np_p0, 2] + xr[self.np_p1, 2])
        d = self.device
        self.bend = dict(R=pin_radius, mu=mu_pin, Rc=Rc, zm=zm, cy=-Rc, phi=0.0, pin_y=0.0,
                         s_arc=Rc * np.pi / 2, s_end=zm - self.cfg.clamp_len, pin_v=0.0,
                         pulling=0, t=0.0, phi_fn=lambda t: 0.0)
        self.q_rest = wp.array(q0, dtype=wp.quat, device=d)
        self.clamped_i = wp.array(self.clamped_seg.astype(np.int32), dtype=int, device=d)
        self.seg_side = wp.array(np.where(mid_z < zm, -1.0, 1.0), dtype=float, device=d)
        self.use_vref = 1
        self.pull_speed = 0.0

    def _drive(self, dt):
        b = self.bend
        if b["pulling"]:
            phi_next = b["phi"]
        else:
            phi_next = b["phi_fn"](b["t"] + dt)
        wp.launch(drive_wrap, self.n_particles,
                  inputs=[self.x, self.x_rest, self.flag, self.vref, b["phi"], phi_next, dt, b["zm"], b["Rc"],
                          b["cy"], b["pin_v"], b["s_arc"], b["s_end"], b["pulling"]], device=self.device)
        wp.launch(drive_clamp_quats, self.n_segments,
                  inputs=[self.q, self.q_rest, self.clamped_i, self.seg_side, b["phi"]], device=self.device)

    def _advance_drive(self, dt):
        b = self.bend
        if b["pulling"]:
            b["pin_y"] += b["pin_v"] * dt
        else:
            b["t"] += dt
            b["phi"] = b["phi_fn"](b["t"])

    def pin_centre(self):
        b = self.bend
        return wp.vec3(0.0, b["cy"] + b["pin_y"], b["zm"])

    def _solve_pin(self, pin_c, pin_dx, dt):   # pins.PinsSim overrides this for several pins
        b = self.bend
        wp.launch(solve_pin, self.n_segments,
                  inputs=[self.x, self.x_prev, self.w, self.p0, self.p1, self.broken, self.radius, self.rest_len,
                          self.poisson, pin_c, b["R"], b["mu"], pin_dx, self.delta, self.count, self.pin_force,
                          self.dissip, dt], device=self.device)

    # one substep
    def _substep(self, query_r):
        d, dt, ns, npt = self.device, self.cfg.dt, self.n_segments, self.n_particles
        wp.launch(advance_time, 1, inputs=[self.t, self.disp, dt, self.pull_speed], device=d)
        wp.launch(integrate_particles, npt, inputs=[self.x, self.v, self.x_prev, self.w, self.flag, self.x_rest,
                                                    self.gravity, dt, self.damp, self.disp, self.pull_speed, self.axis,
                                                    self.u_ref, self.pull_gauge, self.vref,
                                                    self.use_vref], device=d)
        wp.launch(integrate_rotations, ns, inputs=[self.q, self.omega, self.q_prev, self.wq, dt, self.damp], device=d)
        b = self.bend
        if b is not None:
            self._advance_drive(dt)
            self._drive(dt)
            pin_c = self.pin_centre()
            pin_dx = wp.vec3(0.0, b["pin_v"] * dt if b["pulling"] else 0.0, 0.0)
        wp.launch(zero_vec3, ns, inputs=[self.lam_s], device=d)
        wp.launch(zero_vec3, self.n_pairs, inputs=[self.lam_b], device=d)
        for _ in range(self.cfg.iterations):
            for c in (0, 1):
                wp.launch(solve_stretch, ns, inputs=[self.x, self.q, self.w, self.wq, self.p0, self.p1, self.rest_len,
                                                     self.parity, self.broken, self.compliance, self.stiffening,
                                                     self.eps_p, self.lam_s, c, dt], device=d)
            for c in (0, 1):
                wp.launch(solve_bend_twist, self.n_pairs, inputs=[self.q, self.wq, self.pa, self.pb, self.ppar,
                                                                  self.broken, self.prest, self.pcomp, self.lam_b,
                                                                  c, dt], device=d)
            wp.launch(solve_contacts, ns, inputs=[self.grid.id, self.x, self.x_prev, self.w, self.p0, self.p1,
                                                  self.fiber, self.local, self.broken, self.radius, self.rest_len,
                                                  self.poisson, self.mu, self.mid, query_r,
                                                  self.delta, self.count, self.n_contacts,
                                                  self.dissip, dt], device=d)
            if b is not None:
                self._solve_pin(pin_c, pin_dx, dt)
            wp.launch(apply_deltas, npt, inputs=[self.x, self.delta, self.count], device=d)
        wp.launch(update_velocities, npt, inputs=[self.x, self.x_prev, self.v, self.w, dt], device=d)
        if self.cfg.rel_damp > 0.0:
            wp.launch(relative_damping, ns, inputs=[self.x, self.x_prev, self.w, self.p0, self.p1, self.broken,
                                                    self.cfg.rel_damp, dt, self.dv], device=d)
            wp.launch(apply_dv, npt, inputs=[self.v, self.w, self.dv], device=d)
        wp.launch(update_angular, ns, inputs=[self.q, self.q_prev, self.omega, self.wq, dt], device=d)
        if self.use_bend:
            wp.launch(zero_float, ns, inputs=[self.kappa], device=d)
            wp.launch(segment_curvature, self.n_pairs, inputs=[self.q, self.pa, self.pb, self.broken, self.prest,
                                                               self.pair_len, self.kappa], device=d)
        wp.launch(plasticity_and_breaks, ns, inputs=[self.x, self.p0, self.p1, self.rest_len, self.yield_strain,
                                                     self.hardening, self.eps_set, self.slip_frac,
                                                     self.slip_strain, self.eps_slip, self.eps_p,
                                                     self.break_strain,
                                                     self.broken, self.break_time, self.t,
                                                     self.compliance, self.stiffening, self.dissip,
                                                     self.kappa, self.radius, self.bend_factor,
                                                     self.s_break], device=d)
        wp.launch(clamp_force, ns, inputs=[self.x, self.q, self.p0, self.p1, self.rest_len, self.compliance,
                                           self.stiffening, self.eps_p, self.flag, self.broken, self.axis,
                                           self.force], device=d)

    def set_pull_speed(self, speed):
        """Change the clamp speed; in a pull test also shift the particles' homogeneous
        stretch velocity so the change does not shock the (mass-scaled) specimen."""
        if self.pull_gauge > 0.0 and speed != self.pull_speed:
            wp.launch(shift_affine_velocity, self.n_particles,
                      inputs=[self.v, self.w, self.u_ref, self.axis, speed - self.pull_speed],
                      device=self.device)
        self.pull_speed = speed

    def frame(self, substeps):
        """Advance `substeps` substeps; returns mean clamp force over them (N)."""
        d = self.device
        wp.launch(compute_midpoints, self.n_segments, inputs=[self.x, self.p0, self.p1, self.broken, self.mid,
                                                              self.seg_len], device=d)
        lmax = float(self.seg_len.numpy().max())
        query_r = lmax + 2.0 * self.r_max + 0.5 * self.r_max
        self.grid.build(self.mid, query_r)
        self.force.zero_()
        self.pin_force.zero_()
        self.n_contacts.zero_()
        for _ in range(substeps):
            self._substep(query_r)
        wp.launch(segment_tension, self.n_segments, inputs=[self.x, self.q, self.p0, self.p1, self.rest_len,
                                                             self.compliance, self.stiffening, self.eps_p,
                                                             self.broken, self.tension], device=d)
        wp.launch(segment_axial, self.n_segments, inputs=[self.x, self.q, self.p0, self.p1, self.rest_len,
                                                          self.compliance, self.stiffening, self.eps_p,
                                                          self.broken, self.axis, self.axial], device=d)
        self.dissip_total += self.dissip.numpy().astype(np.float64)
        self.dissip.zero_()
        return float(self.force.numpy()[0]) / substeps
