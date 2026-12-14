"""Bend over a pin (phase 2a): the rope is wrapped 180 deg around a rigid pin of diameter D
(U shape, both legs clamped), then the pin is pulled away from the clamps until failure.

Bend efficiency = peak pin load / (2 x straight break load of the same rope, same length,
same seed). With the same seed the Weibull break strains of every segment are identical,
so the comparison is paired: only the geometry differs.

Literature (docs/literature.md): wire rope keeps ~50 % at D/d = 1, 65 % at 2, 75 % at 4,
83 % at 8, 86 % at 10, 95 % at 40 (WRTB / Crosby); HMPE 50 / 65 / ~100 % at 1 / 2 / >= 8.
"""
import time

import numpy as np

from .geometry import RopeSpec
from .solver import RopeSim, SimConfig


def bend_length(spec_fn, d_rope, D_over_d, lay, clamp_len=3e-3):
    """Specimen length: per side clamp + straight leg (>= 2 lay lengths and >= 6 d) + the
    quarter turn on the pin."""
    Rc = 0.5 * D_over_d * d_rope + 0.5 * d_rope
    leg = max(2.0 * lay, 6.0 * d_rope)
    return 2.0 * (clamp_len + leg + 0.5 * np.pi * Rc)


def _smooth(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


class LegProbe:
    """Tension in each leg from the fiber tensions across a cut plane in the middle of the
    leg (rest arc s_cut from the middle), projected on the leg direction (y)."""

    def __init__(self, sim):
        b = sim.bend
        xr = sim.x_rest.numpy().astype(np.float64)
        self.p0, self.p1 = sim.np_p0, sim.np_p1
        s_cut = 0.5 * (b["s_arc"] + b["s_end"])
        za, zc = xr[self.p0, 2], xr[self.p1, 2]
        lo, hi = np.minimum(za, zc), np.maximum(za, zc)
        self.cross = [np.where((lo < z) & (hi >= z))[0] for z in (b["zm"] - s_cut, b["zm"] + s_cut)]

    def measure(self, sim):
        x = sim.x.numpy().astype(np.float64)
        T = sim.tension.numpy().astype(np.float64)
        out = []
        for cs in self.cross:
            d = x[self.p1[cs]] - x[self.p0[cs]]
            ln = np.linalg.norm(d, axis=1)
            out.append(float(np.sum(T[cs] * np.abs(d[:, 1]) / np.maximum(ln, 1e-12))))
        return out


def run_bend(spec: RopeSpec, pin_radius, mu_pin=0.2, seed=0, iterations=None, max_strain=None,
             wrap_substeps=40000, settle_substeps=4000, pull_substeps=None,
             substeps_per_frame=100, cut=None, verbose=True):
    """pull_substeps None: pin speed from the quasi-static rule (tensile.QS_SPEED)."""
    from .tensile import QS_CFG, QS_SPEED
    cfg = SimConfig(seed=seed, iterations=iterations or spec.solver_iterations, **QS_CFG)
    sim = RopeSim(spec, cfg)
    if cut is not None:
        cut(sim)
    sim.setup_bend(pin_radius, mu_pin, gap=0.02 * spec.diameter())
    b = sim.bend
    T_wrap = wrap_substeps * cfg.dt
    b["phi_fn"] = lambda t: 0.5 * np.pi * _smooth(t / T_wrap)
    probe = LegProbe(sim)
    if max_strain is None:
        max_strain = spec.max_strain or 6.0 * spec.material.break_strain

    rec = dict(phase=[], pin_y=[], legs=[], pin_force=[], n_broken=[], n_contacts=[], x=[], tension=[],
               broken=[], kappa=[])
    t0 = time.time()

    def record(phase, substeps):
        rec["phase"].append(phase)
        rec["pin_y"].append(b["pin_y"])
        rec["legs"].append(probe.measure(sim))
        rec["pin_force"].append(sim.pin_force.numpy()[0] / substeps)
        br = sim.broken.numpy()
        rec["n_broken"].append(int(br.sum()))
        rec["n_contacts"].append(int(sim.n_contacts.numpy()[0]) // substeps)
        rec["x"].append(sim.x.numpy().astype(np.float32))
        rec["tension"].append(sim.tension.numpy().astype(np.float32))
        rec["broken"].append(br.astype(np.uint8))
        rec["kappa"].append(sim.kappa.numpy().astype(np.float32))   # bend-term curvature

    n_wrap = (wrap_substeps + settle_substeps) // substeps_per_frame
    for f in range(n_wrap):
        sim.frame(substeps_per_frame)
        if f % 4 == 0 or f == n_wrap - 1:
            record(0, substeps_per_frame)
        if verbose and f % 50 == 0:
            L = rec["legs"][-1]
            print(f"  wrap {f:4d} phi {np.degrees(b['phi']):6.1f} legs {L[0]:8.1f} {L[1]:8.1f} N "
                  f"broken {rec['n_broken'][-1]}")

    b["pulling"] = 1
    b["phi"] = 0.5 * np.pi
    if pull_substeps is None:
        n = max(96000, max_strain * b["s_end"] / (QS_SPEED * sim.min_wave_speed * cfg.dt))
        pull_substeps = int(np.ceil(n / substeps_per_frame)) * substeps_per_frame
    b["pin_v"] = max_strain * b["s_end"] / (pull_substeps * cfg.dt)
    if b["pin_v"] > 2 * QS_SPEED * sim.min_wave_speed:
        print(f"  WARNING: pin speed {b['pin_v']:.3g} m/s not << wave speed {sim.min_wave_speed:.3g} m/s")
    peak, below = 0.0, 0
    for f in range(pull_substeps // substeps_per_frame):
        sim.frame(substeps_per_frame)
        record(1, substeps_per_frame)
        load = sum(rec["legs"][-1])
        peak = max(peak, load)
        # after rupture the loose ends slide around the pin (capstan friction) and are dragged
        # by the damping, so the load does not fall to zero: stop at half the peak
        failed = rec["n_broken"][-1] > 0 and load < 0.5 * peak
        below = below + 1 if failed else 0
        if verbose and f % 25 == 0:
            L = rec["legs"][-1]
            print(f"  pull {f:4d} pin {1e3 * b['pin_y']:7.2f} mm legs {L[0]:8.1f} {L[1]:8.1f} N "
                  f"pin force y {rec['pin_force'][-1][1]:9.1f} broken {rec['n_broken'][-1]}")
        if below >= 10:
            break

    out = {k: np.array(v) for k, v in rec.items()}
    xr = sim.x_rest.numpy()
    mid_z = 0.5 * (xr[sim.np_p0, 2] + xr[sim.np_p1, 2])
    out.update(name=spec.name, pin_radius=pin_radius, d_rope=spec.diameter(), Rc=b["Rc"], mu_pin=mu_pin,
               s_arc=b["s_arc"], s_end=b["s_end"], seg_s=np.abs(mid_z - b["zm"]), p0=sim.np_p0, p1=sim.np_p1,
               fiber=sim.fiber.numpy(), strand=np.array(spec.strand), radius=sim.radius.numpy(),
               break_time=sim.break_time.numpy(), mass_scale=sim.mass_scale, elapsed=time.time() - t0,
               peak=peak)
    return out


def break_regions(res, t_first=None):
    """Where the first breaks happened: on the pin, in the free leg, or at the clamp."""
    bt = res["break_time"]
    hit = np.where(bt >= 0)[0]
    if len(hit) == 0:
        return {}
    order = hit[np.argsort(bt[hit])]
    first = order[: max(1, len(order) // 4)]
    s = res["seg_s"][first]
    reg = np.where(s <= res["s_arc"] + 0.5 * res["d_rope"], "pin",
                   np.where(s >= res["s_end"] - 2e-3, "clamp", "leg"))
    return {k: int(np.sum(reg == k)) for k in ("pin", "leg", "clamp")}
