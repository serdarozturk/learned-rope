"""Load-controlled cyclic test: pull to an upper load, return to a lower load, repeat.

Quasi-static (mass-scaled) like the tensile test, so it measures rate-independent
hysteresis only: interfiber friction, plasticity and structural settling.
"""
import time

import numpy as np

from .geometry import RopeSpec
from .solver import RopeSim, SimConfig


def run_cyclic(spec: RopeSpec, mbl, lo=0.004, hi=0.20, cycles=10, speed=None,
               substeps_per_frame=100, seed=0, iterations=None, max_frames=20000, verbose=True,
               speed_factor=1.0, load_cell="clamp", strain_top=None, smooth=5):
    """Cycle the clamp between loads lo*mbl and hi*mbl (N).

    speed: clamp speed (m/s); default is the quasi-static speed of the tensile test
    (tensile.QS_SPEED), so results are comparable with the calibration runs.
    load_cell: "clamp" or "section" (mean of the five sections of tensile.AVG_PLANES, for
    the shock cord, whose clamp reading is low and noisy past sheath lock). With "section"
    the reversals use the mean of the last `smooth` frames.
    strain_top: reverse at this strain instead of at the upper load.
    """
    from .tensile import AVG_PLANES, QS_CFG, QS_SPEED, section_force
    section = load_cell == "section"
    cfg = SimConfig(seed=seed, iterations=iterations or spec.solver_iterations, **QS_CFG)
    sim = RopeSim(spec, cfg)
    gauge = spec.length - 2 * cfg.clamp_len
    if speed is None:
        speed = QS_SPEED * sim.min_wave_speed
    speed *= speed_factor
    sim.pull_gauge = gauge
    if speed > 2 * QS_SPEED * sim.min_wave_speed:
        print(f"  WARNING: speed {speed:.3g} m/s is not << slowest wave speed {sim.min_wave_speed:.3g} m/s")

    rec = dict(strain=[], force=[], force_clamp=[], cycle=[], direction=[], n_broken=[], eps_p_mean=[], dissip=[])
    direction, cycle, since_turn = 1, 0, 0
    t0 = time.time()
    for f in range(max_frames):
        sim.set_pull_speed(direction * speed)
        d0 = float(sim.disp.numpy()[0])
        force = sim.frame(substeps_per_frame)
        d1 = float(sim.disp.numpy()[0])
        strain = d1 / gauge
        # the force is the mean over the frame: pair it with the mid-frame strain, otherwise
        # loading and unloading branches shift apart and the loop area is biased
        strain_mid = 0.5 * (d0 + d1) / gauge
        broken = int(sim.broken.numpy().sum())
        rec["strain"].append(strain_mid)
        rec["force_clamp"].append(force)
        if section:
            # end-of-frame reading: pair it with the end-of-frame strain
            x, axial = sim.x.numpy(), sim.axial.numpy()
            force = float(np.mean([section_force(x, axial, sim.np_p0, sim.np_p1, p) for p in AVG_PLANES]))
            rec["strain"][-1] = strain
        rec["force"].append(force)
        since_turn += 1
        if section:
            force = float(np.mean(rec["force"][-smooth:]))
            if since_turn < smooth:   # the mean still contains the other branch
                force = np.nan
        if verbose and section and f % 50 == 0:
            print(f"  frame {f:5d} cycle {cycle} strain {strain:7.4f} section {force:7.1f} N "
                  f"clamp {rec['force_clamp'][-1]:7.1f} N  {time.time() - t0:5.0f} s", flush=True)
        rec["cycle"].append(cycle)
        rec["direction"].append(direction)
        rec["n_broken"].append(broken)
        rec["eps_p_mean"].append(float(sim.eps_p.numpy().mean()))
        rec["dissip"].append(sim.dissip_total.copy())   # running total, J (3 components)
        at_top = strain >= strain_top if strain_top is not None else force >= hi * mbl
        if direction > 0 and at_top:
            direction, since_turn = -1, 0
            if verbose:
                print(f"  cycle {cycle:2d} top    strain {strain:7.4f} force {force:8.1f} N broken {broken}")
        elif direction < 0 and force <= lo * mbl:
            if verbose:
                print(f"  cycle {cycle:2d} bottom strain {strain:7.4f} force {force:8.1f} N")
            cycle += 1
            direction, since_turn = 1, 0
            if cycle >= cycles:
                break
        elif direction < 0 and strain <= 0.0:
            # the rope went slack before reaching the lower load: start the next cycle
            cycle += 1
            direction, since_turn = 1, 0
            if cycle >= cycles:
                break
    out = {k: np.array(v) for k, v in rec.items()}
    out.update(name=spec.name, gauge=gauge, mbl=mbl, lo=lo, hi=hi, speed=speed,
               mass_scale=sim.mass_scale, elapsed=time.time() - t0,
               x_final=sim.x.numpy(), eps_p_final=sim.eps_p.numpy())
    return out


def cycle_metrics(res):
    """Per cycle: strain at top and bottom, secant stiffness (EA/MBL), loading work and loop
    area (both per unit gauge length and per MBL, i.e. in units of MBL*strain).

    Two loss ratios (energy lost / loading work):
      loss        loop area of the force-strain record. Scatters by ~+-10 % on narrow loops:
                  the loop is a small difference of two large, noisy integrals.
      loss_int    dissipation summed from the solver's internal variables (plastic set,
                  hysteresis slider, fiber-fiber friction), exact up to the friction estimate.
                  dissip_parts splits it, in the same units.
    """
    eps, F, cyc, mbl = res["strain"], res["force"] / res["mbl"], res["cycle"], res["mbl"]
    D = res.get("dissip")
    scale = 1.0 / (res["mbl"] * res["gauge"])   # J -> MBL * strain
    rows = []
    idx = np.arange(len(cyc))
    for c in np.unique(cyc):
        m = cyc == c
        e, f, d = eps[m], F[m], res["direction"][m]
        if (d < 0).sum() < 2:
            continue
        top = np.argmax(e)
        up, down = slice(0, top + 1), slice(top, len(e))
        w_load = np.trapezoid(f[up], e[up])
        w_unload = -np.trapezoid(f[down], e[down])
        row = dict(
            cycle=int(c), strain_top=float(e[top]), strain_bottom=float(e[-1]),
            krd=float((f[top] - f[-1]) / max(e[top] - e[-1], 1e-9)),
            work_load=float(w_load), loop=float(w_load - w_unload),
            loss=float((w_load - w_unload) / max(w_load, 1e-12)),
        )
        if D is not None and len(D):
            i0, i1 = idx[m][0], idx[m][-1]
            prev = D[i0 - 1] if i0 > 0 else np.zeros(3)
            parts = (D[i1] - prev) * scale
            row.update(dissip_parts=[float(p) for p in parts],
                       loss_int=float(parts.sum() / max(w_load, 1e-12)))
        rows.append(row)
    return rows
