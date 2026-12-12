"""Diagnose the steel strand modulus: settling gap, core wire size, solver iterations, length.

Each variant: quasi-static tensile test, secant modulus between 10 % and 40 % of the peak
(clamp displacement over gauge), and the outer / core wire strain ratio at 40 % of the peak
compared with cos^2 of the lay angle (no settling).

  uv run python scripts/steel_modulus_diag.py
"""
import json

import numpy as np
import warp as wp

from rope_sim import geometry as g
from rope_sim.materials import steel_grade
from rope_sim.tensile import run_tensile

D = 9.3e-3
LAY = 16 * D
AREA = 52e-6


def pc(length, gap, core_ratio, seg=2.0e-3):
    r = (AREA / np.pi / (6 + core_ratio ** 2)) ** 0.5
    rc = r * core_ratio
    if gap == "tight":
        gap = g.tight_strand_gap(r, rc, LAY)
    spec = g.steel_cable(length=length, seg=seg, r=r, lay=LAY, core_r=rc, gap=gap)
    spec.material = steel_grade(1770)
    spec.materials = [spec.material] * len(spec.materials)
    return spec, (rc + r) * gap


VARIANTS = [
    # label, length, gap, core ratio, iterations
    ("baseline gap 1.06, 0.5 m", 0.5, 1.06, 1.0, 1),
    ("gap 1.06, 4 iterations", 0.5, 1.06, 1.0, 4),
    ("gap 1.06, 0.25 m", 0.25, 1.06, 1.0, 1),
    ("tight, equal wires", 0.5, "tight", 1.0, 1),
    ("tight, core +2 %", 0.5, "tight", 1.02, 1),
]


def main():
    wp.config.quiet = True
    wp.init()
    rows = []
    for label, length, gap, cr, it in VARIANTS:
        spec, R = pc(length, gap, cr)
        cos_a = LAY / np.hypot(LAY, 2 * np.pi * R)
        res = run_tensile(spec, seed=0, iterations=it, verbose=False)
        s, f = res["strain"], res["force"]
        ip = int(np.argmax(f))
        peak = f[ip]
        i1, i4 = int(np.argmax(f >= 0.1 * peak)), int(np.argmax(f >= 0.4 * peak))
        E = (f[i4] - f[i1]) / (s[i4] - s[i1]) / AREA
        # tangent modulus at 40-70 % of the peak (after any settling)
        i7 = int(np.argmax(f >= 0.7 * peak))
        E_hi = (f[i7] - f[i4]) / (s[i7] - s[i4]) / AREA
        x0, x = res["x"][0], res["x"][i4]
        L0 = np.linalg.norm(x0[res["p1"]] - x0[res["p0"]], axis=1)
        eps = np.linalg.norm(x[res["p1"]] - x[res["p0"]], axis=1) / L0 - 1
        fib = res["fiber"]
        ratio = eps[fib != 0].mean() / eps[fib == 0].mean()
        # load at 1 % extension (ASTM A416: >= 90 % of the minimum breaking load)
        j1 = int(np.argmax(s >= 0.01))
        row = dict(label=label, gap=float(gap if not isinstance(gap, str) else R / ((1 + cr) * spec.radii[1])),
                   core_ratio=cr, iterations=it, peak_kN=peak / 1e3, E_10_40_GPa=E / 1e9,
                   E_40_70_GPa=E_hi / 1e9, outer_core_strain_ratio=float(ratio),
                   cos2_lay=float(cos_a ** 2), load_at_1pct_over_peak=float(f[j1] / peak),
                   analytic_E_GPa=200 * (cr ** 2 + 6 * cos_a ** 3) / (cr ** 2 + 6))
        rows.append(row)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}), flush=True)


if __name__ == "__main__":
    main()
