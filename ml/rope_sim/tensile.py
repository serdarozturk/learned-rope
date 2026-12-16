"""Quasi-static tensile test: clamp both ends, pull the top clamp along +z until failure."""
import time

import numpy as np

from .geometry import RopeSpec
from .solver import RopeSim, SimConfig


# Quasi-static pull (2026-12-13, see notes "Pull speed"): with mass scaling the axial wave
# speed is only a few m/s, and a pull at 10 % of it made the clamp force include inertia and
# the damping force (a cut strand cost nothing, the intact strength was 18 % too high). At
# 1.25 % of the slowest wave speed the strength changes < 2 % when slowing down further and
# the clamp force equals the fiber tension across the rope.
QS_SPEED = 0.0125                                  # pull speed / slowest axial wave speed
# damping used with it; protected ends 3 cm (a test termination that does not break first,
# like a splice or a capstan grip; see notes "Termination: protected ends")
QS_CFG = dict(abs_damp_scale=0.25, rel_damp=0.1, grip_len=0.03)


def section_force(x, axial, p0, p1, frac=0.5):
    """Axial load across a plane through the specimen (default mid length), from the axial
    component of each crossing segment's full stretch-shear force (`sim.axial`) at the end of
    the frame: a second load cell, independent of the clamp. The clamp force averages the
    segments entering the clamp over the frame's substeps; where a fine sheath jams against
    the clamped core (6 mm shock cord) those segments vibrate and that average is wrong,
    while the section stays smooth (notes, "Shock cord 6 mm")."""
    z = x[:, 2]
    zp = z.min() + frac * (z.max() - z.min())
    za, zb = z[p0], z[p1]
    cross = (za - zp) * (zb - zp) < 0
    # axial = force on p0 along +z: tension when p1 lies above the plane
    return float(np.sum(axial[cross] * np.sign(zb[cross] - za[cross])))


# Planes for the averaged section load. One section of the shock cord at 1-4 iterations
# scatters by 10-50 % around the converged value (the fine sheath's segment forces are not
# converged where strands cross); the mean of five sections is within ~4 % of 16
# iterations at 4 iterations (notes, "Shock cord past sheath lock").
AVG_PLANES = (0.2, 0.35, 0.5, 0.65, 0.8)


def run_tensile(spec: RopeSpec, max_strain=None, substeps_total=None, substeps_per_frame=100,
                seed=0, iterations=None, verbose=True, prepare=None, cfg_kw=None, stop_frac=0.05):
    """Pull until the rope has fully failed (force < 2% of peak) or max_strain is reached.

    Helical fibers can straighten after the core breaks, so ropes keep carrying load
    well past the fiber break strain; max_strain leaves room for that.
    substeps_total None: as many as the quasi-static speed QS_SPEED needs.
    stop_frac: stop once fibers have broken and the force is below this fraction of the
    peak for 10 frames; raise it when only the peak matters (the pull after the break is
    most of the run time of a nylon test).
    """
    iterations = iterations or spec.solver_iterations
    cfg = SimConfig(seed=seed, iterations=iterations, **{**QS_CFG, **(cfg_kw or {})})
    sim = RopeSim(spec, cfg)
    if prepare is not None:
        prepare(sim)   # e.g. cut fibers before the test (damage.cut_fibers)
    gauge = spec.length - 2 * cfg.clamp_len
    if max_strain is None:
        max_strain = spec.max_strain or 6.0 * spec.material.break_strain
    if substeps_total is None:
        n = max_strain * gauge / (QS_SPEED * sim.min_wave_speed * cfg.dt)
        n = max(n, 96000)   # at least ~1000 frames for the force curve (steel needs far fewer)
        substeps_total = int(np.ceil(n / substeps_per_frame)) * substeps_per_frame
    n_frames = substeps_total // substeps_per_frame
    sim.pull_gauge = gauge
    sim.set_pull_speed(max_strain * gauge / (substeps_total * cfg.dt))
    if sim.pull_speed > 2 * QS_SPEED * sim.min_wave_speed:
        print(f"  WARNING: pull speed {sim.pull_speed:.3g} m/s is not << slowest wave speed "
              f"{sim.min_wave_speed:.3g} m/s; the test is not quasi-static")

    frames = dict(strain=[], force=[], section_force=[], section_force_avg=[], n_broken=[], n_contacts=[],
                  x=[], tension=[], axial=[], broken=[], eps_p=[])
    p0, p1 = sim.np_p0, sim.np_p1
    peak, below = 0.0, 0
    n_cut = int(sim.broken.numpy().sum())
    t0 = time.time()
    for f in range(n_frames):
        force = sim.frame(substeps_per_frame)
        disp = float(sim.disp.numpy()[0])
        broken = sim.broken.numpy()
        frames["strain"].append(disp / gauge)
        x = sim.x.numpy()
        tension = sim.tension.numpy()
        frames["force"].append(force)
        axial = sim.axial.numpy()
        frames["section_force"].append(section_force(x, axial, p0, p1))
        frames["section_force_avg"].append(float(np.mean([section_force(x, axial, p0, p1, p)
                                                          for p in AVG_PLANES])))
        frames["axial"].append(axial.astype(np.float32))
        frames["n_broken"].append(int(broken.sum()))
        frames["n_contacts"].append(int(sim.n_contacts.numpy()[0]) // substeps_per_frame)
        frames["x"].append(x.astype(np.float32))
        frames["tension"].append(tension.astype(np.float32))
        frames["broken"].append(broken.astype(np.uint8))
        frames["eps_p"].append(sim.eps_p.numpy().astype(np.float32))
        peak = max(peak, force)
        # only count as failed once fibers have actually broken (start-up transients can
        # briefly exceed the force of soft ropes)
        failed = int(broken.sum()) > n_cut and peak > 0 and force < stop_frac * peak
        below = below + 1 if failed else 0
        if verbose and f % 25 == 0:
            print(f"  frame {f:4d} strain {disp / gauge:7.4f} force {force:10.2f} N "
                  f"broken {int(broken.sum()):4d} contacts {frames['n_contacts'][-1]:5d}")
        if below >= 10:
            break
    elapsed = time.time() - t0

    out = {k: np.array(v) for k, v in frames.items()}
    out.update(
        name=spec.name, material=spec.material.name, gauge=gauge, mass_scale=sim.mass_scale,
        p0=sim.np_p0, p1=sim.np_p1, fiber=sim.fiber.numpy(), strand=np.array(spec.strand),
        radius=sim.radius.numpy(), break_time=sim.break_time.numpy(),
        break_strain=sim.break_strain.numpy(), seg_material=sim.seg_material,
        material_names=np.array(sim.material_names), elapsed=elapsed,
    )
    return out
