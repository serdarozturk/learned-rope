"""Compare simulated tensile tests of real rope products against their datasheets.

  uv run python scripts/calibrate.py [steel rope3 braid elastic]

Specimen length 25 cm (rope tests use long specimens, and strength depends on length).
Elongation "at x % of break load" is measured from the strain at 2 % of the peak load,
as an approximation of a bedded-in rope (the datasheets quote bedded-in values).
Writes ml/data/calibration/<name>.npz and docs/calibration.md + docs/calibration.png.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import warp as wp

from rope_sim.products import PRODUCTS
from rope_sim.tensile import run_tensile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "calibration"
DOCS = ROOT.parent / "docs"
LENGTH = float(os.environ.get("CAL_LENGTH", "0.25"))


def first_crossing(x, y, level):
    i = int(np.argmax(y >= level))
    if y[i] < level:
        return float("nan")
    if i == 0:
        return float(x[0])
    return float(np.interp(level, [y[i - 1], y[i]], [x[i - 1], x[i]]))


def evaluate(res, target):
    s, f = res["strain"], res["force"]
    # skip the start-up transient (contact settling in the first frames); not for steel,
    # which reaches half its break load below 0.5 % strain
    start = 0 if "steel" in res["material"] else int(np.argmax(s >= 0.002))
    s, f = s[start:], f[start:]
    ip = int(np.argmax(f))
    peak = float(f[ip])
    s0 = first_crossing(s[:ip + 1], f[:ip + 1], 0.02 * peak)
    out = dict(peak_kN=peak / 1000, strain_at_peak=float(s[ip]), strain_at_peak_bedded=float(s[ip] - s0))
    out["elongation"] = {
        str(frac): first_crossing(s[:ip + 1], f[:ip + 1], frac * peak) - s0
        for frac in (0.1, 0.2, 0.3, 0.5)
    }
    if target.load_at_elongation:
        # shock cord: from the mean of five sections, as in shockcord_check.py (the clamp
        # misses load past sheath lock)
        e = target.load_at_elongation[0]
        sec = np.convolve(res["section_force_avg"], np.ones(5) / 5, mode="same")
        out["load_at_%g" % e] = float(np.interp(e, res["strain"], sec))
        out["load_at_%g_clamp" % e] = float(np.interp(e, res["strain"], res["force"]))
    return out


def main():
    wp.config.quiet = True
    wp.init()
    names = sys.argv[1:] or list(PRODUCTS)
    DATA.mkdir(parents=True, exist_ok=True)
    summary = {}
    if (DATA / "summary.json").exists():
        summary = json.loads((DATA / "summary.json").read_text())
    for name in names:
        build, target = PRODUCTS[name]
        spec = build(LENGTH)
        mass = spec.linear_mass() * 1000
        print(f"== {spec.name}: {len(spec.fibers)} fibers, diameter {spec.diameter() * 1000:.2f} mm, "
              f"mass {mass:.1f} g/m (target {target.mass_g_per_m}), area scale "
              f"{sorted(set(round(a, 2) for a in spec.area_scale))}")
        # break load scatters ~5 % between seeds: average two (one for the shock cord, which
        # has no break target and is slow)
        n_seeds = 1 if not target.min_break_kN else int(os.environ.get("CAL_SEEDS", "2"))
        iters = os.environ.get("ROPE_ITERS")   # default: the product's solver_iterations
        runs = [run_tensile(build(LENGTH), seed=s, iterations=int(iters) if iters else None,
                            verbose=False) for s in range(n_seeds)]
        res = runs[0]
        np.savez_compressed(DATA / f"{name}.npz", **res)
        ev = evaluate(res, target)
        peaks = [float(r["force"].max()) / 1000 for r in runs]
        ev["peak_kN_seeds"] = peaks
        ev["peak_kN"] = float(np.mean(peaks))
        ev.update(diameter_mm=spec.diameter() * 1000, mass_g_per_m=mass, elapsed=res["elapsed"],
                  segments=int(len(res["p0"])))
        summary[name] = ev
        print("  ", json.dumps(ev))
    (DATA / "summary.json").write_text(json.dumps(summary, indent=1))
    write_report(summary)


def pct(sim, ref):
    return f"{100 * (sim - ref) / ref:+.0f} %"


def write_report(summary):
    rows = []
    for name, (build, t) in PRODUCTS.items():
        if name not in summary:
            continue
        ev = summary[name]
        lines = [f"### {t.name}", "", f"Source: [{t.source}]({t.url}). {t.notes}", "",
                 "| Quantity | Datasheet | Simulation | Difference |", "| --- | --- | --- | --- |",
                 f"| Diameter | {t.diameter_mm} mm | {ev['diameter_mm']:.1f} mm | |",
                 f"| Mass | {t.mass_g_per_m} g/m | {ev['mass_g_per_m']:.1f} g/m | (fitted) |"]
        if t.min_break_kN:
            ref = t.avg_break_kN or t.min_break_kN
            kind = "average" if t.avg_break_kN else "minimum"
            lines.append(f"| Break load ({kind}) | {ref:.2f} kN | {ev['peak_kN']:.2f} kN | {pct(ev['peak_kN'], ref)} |")
            if t.avg_break_kN:
                lines.append(f"| Break load (minimum) | {t.min_break_kN:.2f} kN | | |")
            if t.termination_eff:
                lo, hi = ref / t.termination_eff[1], ref / t.termination_eff[0]
                ok = "inside" if lo <= ev["peak_kN"] <= hi else "outside"
                lines.append(f"| Free-length break load (datasheet / splice efficiency "
                             f"{t.termination_eff[0]:.0%}-{t.termination_eff[1]:.0%}) | {lo:.2f}-{hi:.2f} kN | "
                             f"{ev['peak_kN']:.2f} kN | {ok} the band |")
            if len(ev.get("peak_kN_seeds", [])) > 1:
                lines.append(f"| Break load per seed | | {', '.join(f'{p:.2f}' for p in ev['peak_kN_seeds'])} kN | |")
        for frac, e in t.elongation_at_load:
            sim = ev["elongation"][str(frac)]
            lines.append(f"| Elongation at {frac:.0%} of break load | {e:.1%} | {sim:.1%} | {100 * (sim - e):+.1f} pt |")
        if t.elongation_at_break:
            sim = ev["strain_at_peak_bedded"]
            lines.append(f"| Elongation at break | {t.elongation_at_break:.1%} | {sim:.1%} | "
                         f"{100 * (sim - t.elongation_at_break):+.1f} pt |")
        if t.load_at_elongation:
            e, lo, hi = t.load_at_elongation
            sim = ev["load_at_%g" % e]
            ok = "inside" if lo <= sim <= hi else "outside"
            lines.append(f"| Load at {e:.0%} elongation | {lo:.0f}-{hi:.0f} N | {sim:.0f} N | {ok} the range |")
        lines.append(f"| Peak / strain at peak (raw) | | {ev['peak_kN']:.2f} kN at {ev['strain_at_peak']:.1%} | |")
        lines.append(f"| Run time | | {ev['elapsed']:.0f} s, {ev['segments']} segments | |")
        rows.append("\n".join(lines))

    md = ["# Calibration against real ropes", "",
          f"25 cm specimens, quasi-static pull (1.25 % of the slowest wave speed, "
          "`tensile.QS_SPEED`), protected ends 3 cm, fiber strength correlated over a lay "
          "length, break load averaged over 2 seeds, 1 solver iteration per substep. Generated by "
          "`ml/scripts/calibrate.py`. Per product the load-bearing area is fitted to the "
          "datasheet mass per metre. Steel and rubber use handbook values; the nylon and "
          "polyester rope yarns are fitted to one datasheet each (break load and one elongation "
          "point; see `ml/rope_sim/materials.py`), the shock cord sheath lay is chosen so the "
          "braid locks just past 100 %. The other rows are then checks, not fits. Elongations "
          "are measured from 2 % of the peak load (approximation of a bedded-in rope).",
          "", "![calibration](calibration.png)", ""]
    md += [r + "\n" for r in rows]
    (DOCS / "calibration.md").write_text("\n".join(md))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [n for n in PRODUCTS if (DATA / f"{n}.npz").exists()]
    fig, axes = plt.subplots(1, len(names), figsize=(4.4 * len(names), 3.6))
    for ax, name in zip(np.atleast_1d(axes), names):
        d = np.load(DATA / f"{name}.npz")
        t = PRODUCTS[name][1]
        ax.plot(d["strain"] * 100, d["force"] / 1000, lw=1.5, label="simulation")
        if t.min_break_kN:
            ax.axhline(t.min_break_kN, color="C3", ls="--", lw=1, label="datasheet min")
        if t.avg_break_kN:
            ax.axhline(t.avg_break_kN, color="C2", ls=":", lw=1, label="datasheet avg")
        if t.load_at_elongation:
            e, lo, hi = t.load_at_elongation
            ax.fill_between([e * 100 - 3, e * 100 + 3], lo / 1000, hi / 1000, color="C3", alpha=0.4,
                            label="datasheet at 100 %")
        ax.set_title(t.name, fontsize=9)
        ax.set_xlabel("strain (%)")
        ax.set_ylabel("force (kN)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(DOCS / "calibration.png", dpi=120)
    print("wrote", DOCS / "calibration.md")


if __name__ == "__main__":
    main()
