"""Compare the two loop-loss measures of the cyclic test (phase 1h):
  loss      loop area of the force-strain record (noisy on narrow loops)
  loss_int  dissipation summed from the solver's internal variables (plastic set, hysteresis
            slider, fiber-fiber friction)
Cases: 6 mm nylon (current fit, two seeds), the previous nylon fit with the old 20 mm lay
(loop loss ~10 % by loop area), 8 mm shock cord to ~100 % (~13 % by loop area).
  uv run python scripts/loss_check.py [nylon] [nylon_old] [shockcord]
"""
import dataclasses
import json
import sys

import numpy as np
import warp as wp

import rope_sim.products as P
from rope_sim import materials as M
from rope_sim.cyclic import cycle_metrics, run_cyclic

wp.config.quiet = True
wp.init()

NYLON_MBL = 8550.0   # simulated break load of the current fit (tune runs), N
CYC_LENGTH = 0.15    # shock cord specimen, as in shockcord_check.py


def old_nylon(length):
    """Phase 1f nylon: 20 mm rope lay and the NYLON_LAY33 yarn fit."""
    saved = P.NYLON_ROPE_LAY
    P.NYLON_ROPE_LAY = 0.020
    try:
        spec = P.nylon_3strand_6mm(length)
    finally:
        P.NYLON_ROPE_LAY = saved
    swap = lambda m: dataclasses.replace(M.NYLON_LAY33, name="nylon") if m is not None and m.name == "nylon" else m
    spec.material = swap(spec.material)
    spec.materials = [swap(m) for m in spec.materials]
    return spec


def report(name, res):
    rows = cycle_metrics(res)
    print(f"== {name}  ({res['elapsed']:.0f} s)")
    print(f"  {'cyc':>3} {'loop':>7} {'internal':>8}   plastic   slider  friction   (share of loading work)")
    for r in rows:
        p = np.array(r["dissip_parts"]) / max(r["work_load"], 1e-12)
        print(f"  {r['cycle']:3d} {r['loss']:7.3f} {r['loss_int']:8.3f}   {p[0]:7.3f}  {p[1]:7.3f}  {p[2]:8.3f}")
    steady = rows[2:] or rows[-1:]
    a = [r["loss"] for r in steady]
    b = [r["loss_int"] for r in steady]
    print(f"  steady: loop {np.mean(a):.3f} +- {np.std(a):.3f}   internal {np.mean(b):.3f} +- {np.std(b):.3f}",
          flush=True)
    return dict(name=name, rows=rows)


def main():
    what = sys.argv[1:] or ["nylon", "nylon_old", "shockcord"]
    out = []
    if "nylon" in what:
        for seed in (0, 1):
            res = run_cyclic(P.nylon_3strand_6mm(0.15), NYLON_MBL, lo=0.004, hi=0.20, cycles=6,
                             seed=seed, verbose=False)
            out.append(report(f"nylon 6 mm, lay 26.4 mm, seed {seed}", res))
    if "nylon_slow" in what:
        res = run_cyclic(P.nylon_3strand_6mm(0.15), NYLON_MBL, lo=0.004, hi=0.20, cycles=6,
                         verbose=False, speed_factor=0.25, max_frames=80000)
        out.append(report("nylon 6 mm, lay 26.4 mm, seed 0, 4x slower", res))
    if "nylon_old" in what:
        res = run_cyclic(old_nylon(0.15), 8110.0, lo=0.004, hi=0.20, cycles=6, verbose=False)
        out.append(report("nylon 6 mm, old fit and 20 mm lay", res))
    if "shockcord" in what:
        res = run_cyclic(P.shockcord(CYC_LENGTH, 8), 60.0, lo=0.03, hi=1.0, cycles=3, verbose=False)
        out.append(report("shock cord 8 mm, 3 cycles to ~100 %", res))
    with open("data/loss_check.json", "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
