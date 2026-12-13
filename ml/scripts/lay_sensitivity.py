"""Sensitivity of the calibrated products to the (unknown) lay lengths.

Each product is rebuilt with all its lay lengths scaled by k (mass per metre kept at the
datasheet value, as for calibration) and pulled to failure. The nylon rope is also cycled
(bedding-in, 0.4-20 % MBL) to get the bedded stiffness. Steel is compared with the
elastic stiffness of a 1x7 strand with straight core and six helical wires,
K = E A (1 + 6 cos^3 alpha) (Costello's thin-rod result without lateral contraction).

  uv run python scripts/lay_sensitivity.py [steel rope3 braid elastic]
Env: LAY_FACTORS (default "0.75,1,1.25"), LAY_LENGTH (default 0.25).
Writes ml/data/lay_sensitivity.json and docs/lay_sensitivity.md.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import warp as wp

from rope_sim import geometry as g
from rope_sim import products as P
from rope_sim.cyclic import cycle_metrics, run_cyclic
from rope_sim.materials import STEEL
from rope_sim.tensile import run_tensile

ROOT = Path(__file__).resolve().parents[2]
FACTORS = [float(v) for v in os.environ.get("LAY_FACTORS", "0.75,1,1.25").split(",")]
LENGTH = float(os.environ.get("LAY_LENGTH", 0.25))

# steel: the calibrated CSA G12 5 mm guy strand (7 x 1.70 mm wires, lay 14 d assumed)
STEEL_R, STEEL_LAY = 0.85e-3, P.GUY_LAY_FACTOR * 5.0e-3


def steel(k, length):
    spec = P.guy_strand_5mm(length)
    mat = spec.material
    spec = g.steel_cable(length=length, seg=1.5e-3, r=STEEL_R, lay=STEEL_LAY * k)
    spec.material, spec.materials = mat, [mat] * len(spec.materials)
    return spec


def rope3(k, length):
    r_strand = 3.0e-3 / (1 + P.GAP * 2 / 3 ** 0.5)
    r = r_strand / (3 * P.GAP)
    spec = g.three_strand(length=length, seg=1.2e-3, r=r, rope_lay=P.NYLON_ROPE_LAY * k, strand_lay=0.012 * k)
    spec.match_mass(23e-3)
    return spec


def braid(k, length):
    spec = g.braided(length=length, seg=1.2e-3, r=0.45e-3, r_core=0.75e-3, lay=0.030 * k, carriers=4,
                     core_lay=0.06 * k, core_material=P.POLYESTER, cover_material=P.POLYESTER_SPUN)
    core = [i for i, s in enumerate(spec.strand) if s == 0]
    cover = [i for i, s in enumerate(spec.strand) if s != 0]
    spec.match_mass(40e-3 * P.CORE_MASS_FRACTION, core)
    spec.match_mass(40e-3, cover)
    return spec


def elastic(k, length):
    spec = g.elastic_cord(length=length, seg=1.0e-3, r=1.05e-3, lay=0.08 * k, sheath_lay=0.008 * k,
                          sheath_r=0.25e-3, core_material=P.RUBBER, sheath_material=P.POLYESTER)
    spec.max_strain = 2.5
    core = [i for i, s in enumerate(spec.strand) if s == 0]
    cover = [i for i, s in enumerate(spec.strand) if s != 0]
    spec.match_mass(48e-3 * P.SHOCK_CORE_MASS_FRACTION, core)
    spec.match_mass(48e-3, cover)
    return spec


BUILDERS = dict(steel=steel, rope3=rope3, braid=braid, elastic=elastic)


def crossing(x, y, level):
    i = int(np.argmax(y >= level))
    if y[i] < level:
        return float("nan")
    return float(np.interp(level, [y[i - 1], y[i]], [x[i - 1], x[i]])) if i else float(x[0])


def tensile_metrics(res, min_strain=0.002):
    """min_strain skips start-up transients of soft ropes; steel reaches 40 % of its peak
    below 0.3 % strain, so it must use 0 (the first steel table used 0.002 and was wrong)."""
    s, f = res["strain"], res["force"]
    start = int(np.argmax(s >= min_strain))
    s, f = s[start:], f[start:]
    ip = int(np.argmax(f))
    peak = float(f[ip])
    s0 = crossing(s[:ip + 1], f[:ip + 1], 0.02 * peak)
    out = dict(peak_kN=peak / 1e3, strain_at_peak=float(s[ip] - s0))
    for frac in (0.1, 0.2, 0.5):
        out[f"elong_{int(frac * 100)}"] = crossing(s[:ip + 1], f[:ip + 1], frac * peak) - s0
    # secant stiffness between 10 % and 40 % of the peak (N per unit strain)
    e1, e4 = crossing(s[:ip + 1], f[:ip + 1], 0.1 * peak), crossing(s[:ip + 1], f[:ip + 1], 0.4 * peak)
    out["EA_secant_kN"] = 0.3 * peak / max(e4 - e1, 1e-9) / 1e3
    out["load_at_100pct_N"] = float(np.interp(1.0, res["strain"], res["force"]))
    return out


def steel_analytic_kN(k):
    lay = STEEL_LAY * k
    R = 2 * STEEL_R * g.tight_strand_gap(STEEL_R, STEEL_R, lay)  # helix radius of the outer wires
    alpha = np.arctan(2 * np.pi * R / lay)
    A = np.pi * STEEL_R ** 2
    return STEEL.E * A * (1 + 6 * np.cos(alpha) ** 3) / 1e3, float(np.degrees(alpha))


def main():
    wp.config.quiet = True
    wp.init()
    names = sys.argv[1:] or list(BUILDERS)
    out_path = ROOT / "ml" / "data" / "lay_sensitivity.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for name in names:
        results[name] = {}
        for k in FACTORS:
            spec = BUILDERS[name](k, LENGTH)
            res = run_tensile(spec, verbose=False)
            m = tensile_metrics(res, min_strain=0.0 if name == "steel" else 0.002)
            m["elapsed"] = res["elapsed"]
            if name == "steel":
                m["EA_analytic_kN"], m["lay_angle_deg"] = steel_analytic_kN(k)
            if name == "rope3":
                cyc = run_cyclic(BUILDERS[name](k, 0.15), m["peak_kN"] * 1e3, cycles=6, verbose=False)
                rows = cycle_metrics(cyc)
                first_lo = cyc["strain"][np.argmax(cyc["force"] >= 0.004 * cyc["mbl"])]
                m["bedded_krd"] = float(np.mean([r["krd"] for r in rows[2:]]))
                m["residual"] = rows[-1]["strain_bottom"] - first_lo
                m["loop_loss"] = float(np.mean([r["loss"] for r in rows[2:]]))
            results[name][str(k)] = m
            print(name, k, json.dumps({a: round(b, 4) for a, b in m.items()}), flush=True)
        out_path.write_text(json.dumps(results, indent=1))
    write_md(results)


def write_md(results):
    cols = {
        "steel": [("peak_kN", "break load kN", 2), ("EA_secant_kN", "EA sim kN", 0),
                  ("EA_analytic_kN", "EA analytic kN", 0), ("lay_angle_deg", "lay angle deg", 1)],
        "rope3": [("peak_kN", "break load kN", 2), ("elong_50", "elong. at 50 %", 3),
                  ("strain_at_peak", "strain at break", 3), ("bedded_krd", "bedded Krd", 2),
                  ("residual", "residual after 6 cycles", 3), ("loop_loss", "loop loss", 2)],
        "braid": [("peak_kN", "break load kN", 2), ("elong_10", "elong. at 10 %", 3),
                  ("elong_20", "elong. at 20 %", 3), ("strain_at_peak", "strain at break", 3)],
        "elastic": [("load_at_100pct_N", "load at 100 % N", 0), ("peak_kN", "break load kN", 2),
                    ("strain_at_peak", "strain at break", 2)],
    }
    lines = ["# Lay length sensitivity", "",
             "All lay lengths of a product scaled by k (k = 1 is the calibrated geometry); mass "
             "per metre kept at the datasheet value. 25 cm specimens, quasi-static. Generated by "
             "`ml/scripts/lay_sensitivity.py`. Elongations from 2 % of the peak load.", ""]
    for name, rows in results.items():
        c = cols[name]
        lines += [f"## {name}", "", "| k | " + " | ".join(h for _, h, _ in c) + " |",
                  "| --- |" + " --- |" * len(c)]
        for k, m in sorted(rows.items(), key=lambda kv: float(kv[0])):
            lines.append(f"| {float(k):g} | " + " | ".join(
                f"{m[key]:.{d}f}" if key in m and m[key] == m[key] else "-" for key, _, d in c) + " |")
        lines.append("")
    (ROOT / "docs" / "lay_sensitivity.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
