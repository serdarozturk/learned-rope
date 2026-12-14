"""Phase 2a: residual strength with cut fibers. Each case is a tensile test of the same
specimen (same length, same seed, so the same Weibull strengths) with some fibers cut at
mid length, compared with the intact test.

  uv run python scripts/cut.py [steel rope3 braid]      (CUT_SEEDS=0,1)

Literature (docs/literature.md, "Cut strands"): residual strength close to the net-area
fraction for small symmetric cuts, lower than it for large or eccentric cuts (BSEE polyester
elements: 1 / 3 / 5 of 9 strands cut -> ~83 / 45 / 27 % at 89 / 67 / 44 % area); for a 1x7
strand with one outer wire cut, <= 86 % (area).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import warp as wp

from rope_sim.damage import cut_fibers, recovery_length, recovery_profile
from rope_sim.products import PRODUCTS
from rope_sim.tensile import run_tensile, section_force

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "cut"
DOCS = ROOT.parent / "docs"
SEEDS = [int(v) for v in os.environ.get("CUT_SEEDS", "0").split(",")]

# product -> (specimen length, [(label, cut fibers, remaining load-bearing area fraction)])
# fiber layout: scratch listing in docs/notes.md (phase 2a)
CASES = {
    "steel": (0.30, [("1 outer wire", [1], 6 / 7), ("2 adjacent outer wires", [1, 2], 5 / 7),
                     ("3 adjacent outer wires", [1, 2, 3], 4 / 7), ("centre wire", [0], 6 / 7)]),
    # fibre ropes 0.6 m: the cut strand of a 0.2 m specimen recovered over ~0.1 m from the cut,
    # i.e. it was carried back by the clamps and the residual read too high
    "rope3": (0.60, [("1 yarn of 21", [2], 20 / 21), ("3 yarns of one strand", [0, 1, 2], 18 / 21),
                     ("1 whole strand of 3", list(range(7)), 14 / 21)]),
    "braid": (0.60, [("1 cover strand of 8", [7], None), ("2 cover strands", [7, 8], None),
                     ("centre core yarn of 7", [0], None)]),
}


def area_fraction(spec, cut):
    A = [np.pi * r * r * a for r, a in zip(spec.radii, spec.area_scale)]
    return 1.0 - sum(A[i] for i in cut) / sum(A)


def load_share(intact, cut, frac=0.8):
    """Share of the axial load across the mid-length plane that the given fibers carry in
    the intact test at `frac` of its peak: the load-weighted counterpart of the area
    fraction (fibers of a rope do not share load in proportion to their area)."""
    F = intact["force"]
    i = int(np.argmax(F))
    j = int(np.argmin(np.abs(F[: i + 1] - frac * F[i])))
    x, ax, p0, p1 = intact["x"][j], intact["axial"][j], intact["p0"], intact["p1"]
    z = x[:, 2]
    zp = z.min() + 0.5 * (z.max() - z.min())
    za, zb = z[p0], z[p1]
    cross = (za - zp) * (zb - zp) < 0
    f = ax * np.sign(zb - za)
    sel = cross & np.isin(intact["fiber"], cut)
    return float(np.sum(f[sel]) / np.sum(f[cross]))


def main():
    wp.config.quiet = True
    wp.init()
    keys = sys.argv[1:] or list(CASES)
    DATA.mkdir(parents=True, exist_ok=True)
    out_path = DATA / "summary.json"
    summary = json.loads(out_path.read_text()) if out_path.exists() else {}
    for key in keys:
        length, cases = CASES[key]
        rows = []
        for seed in SEEDS:
            spec = PRODUCTS[key][0](length)
            ref = run_tensile(spec, seed=seed, verbose=False)
            F0 = float(np.max(ref["force"]))
            print(f"== {spec.name} L {length} m seed {seed}: intact {F0:.0f} N ({ref['elapsed']:.0f} s)", flush=True)
            for label, cut, _ in cases:
                spec = PRODUCTS[key][0](length)
                res = run_tensile(spec, seed=seed, verbose=False, prepare=cut_fibers(cut))
                res["cut_fibers"] = np.array(cut)
                i = int(np.argmax(res["force"]))
                F = float(res["force"][i])
                area = area_fraction(spec, cut)
                # load recovery along a cut fiber at 80 % of the peak (before it)
                j = int(np.argmin(np.abs(res["force"][: i + 1] - 0.8 * F)))
                dz, ratio = recovery_profile(res, ref, cut[0], j, length)
                rec = recovery_length(dz, ratio)
                # load cell check at 80 % of the peak: clamp vs a section a quarter of the
                # length from the cut. Sections within ~5 cm of a cut read up to 10 % high
                # while those further away agree with the clamp within 2 % (notes, "Cut
                # tests"), so the mid-length section is not used here.
                sec = section_force(res["x"][j], res["axial"][j], res["p0"], res["p1"], 0.25) / res["force"][j]
                load = 1.0 - load_share(ref, cut)
                print(f"   {label:26s}: {F:8.0f} N = {F / F0:.3f} of intact (area {area:.3f}, "
                      f"load {load:.3f}); cut fiber back to 90 % at {1e3 * rec:.0f} mm from the cut; "
                      f"section/clamp {sec:.2f} ({res['elapsed']:.0f} s)", flush=True)
                rows.append(dict(seed=seed, label=label, cut=cut, peak=F, intact=F0, residual=F / F0,
                                 area=area, load=load, recovery_90_mm=1e3 * rec, section_over_clamp=sec))
                np.savez_compressed(DATA / f"{key}_{len(rows)}_s{seed}.npz", dz=dz, ratio=ratio,
                                    strain=res["strain"], force=res["force"])
        # keep rows of seeds not run this time (recovery_90_mm of rows from before the
        # recovery fix is dropped: it measured the clamp, not the cut)
        old = [r for r in summary.get(key, {}).get("rows", []) if r["seed"] not in SEEDS]
        for r in old:
            if "load" not in r:
                r["recovery_90_mm"] = None
        summary[key] = dict(name=spec.name, length=length, rows=sorted(old + rows, key=lambda r: r["seed"]))
        out_path.write_text(json.dumps(summary, indent=1))
    plot(summary)


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.plot([0.3, 1], [0.3, 1], "k--", lw=1, label="net-area rule")
    bsee = ([0.89, 0.67, 0.44], [0.83, 0.45, 0.27])
    ax.plot(*bsee, "ks", ms=5, mfc="none", label="BSEE polyester element (1/3/5 of 9 cut)")
    for key, s in summary.items():
        a = [r["area"] for r in s["rows"]]
        f = [r["residual"] for r in s["rows"]]
        ax.plot(a, f, "o", label=f"sim: {s['name']}")
    ax.set_xlabel("remaining load-bearing area fraction")
    ax.set_ylabel("residual strength / intact")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(DOCS / "cut.png", dpi=120)
    print("saved", DOCS / "cut.png")


if __name__ == "__main__":
    main()
