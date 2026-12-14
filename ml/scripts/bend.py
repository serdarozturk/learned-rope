"""Phase 2a: bend over a pin. D/d sweep per product, paired with a straight tensile test of
the same specimen (same length and seed).

  uv run python scripts/bend.py smoke rope3 4        # one bend test, verbose
  uv run python scripts/bend.py run rope3 braid steel  # sweep, saves data/bend + docs/bend.png
  BEND_DD=1,2,4,8  BEND_SEEDS=0,1  BEND_MU=0.2
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import warp as wp

from rope_sim.bend import bend_length, break_regions, run_bend
from rope_sim.products import GUY_LAY_FACTOR, NYLON_ROPE_LAY, PRODUCTS
from rope_sim.tensile import run_tensile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bend"
DOCS = ROOT.parent / "docs"

# product -> (rope diameter m, lay length m)
GEOM = {"rope3": (6e-3, NYLON_ROPE_LAY), "braid": (8e-3, 0.030), "steel": (5e-3, GUY_LAY_FACTOR * 5e-3)}
DD = [float(v) for v in os.environ.get("BEND_DD", "1,2,4,8").split(",")]
SEEDS = [int(v) for v in os.environ.get("BEND_SEEDS", "0").split(",")]
MU = float(os.environ.get("BEND_MU", "0.2"))

# literature: static bend efficiency of wire rope over pins/sheaves (WRTB / Crosby table)
WIRE_DD = [1, 2, 4, 6, 8, 10, 15, 20, 30, 40]
WIRE_EFF = [0.50, 0.65, 0.75, 0.79, 0.83, 0.86, 0.89, 0.91, 0.93, 0.95]
# fibre rope: Horigome & Endo 2016 fit to measured HMPE/PBO (D/d 3-50), Cortland Plasma sling
# basket table (HMPE, design values), D/d ~ 1 band from Hartter 2004 (>= 0.41-0.49), Samson
# (~0.5, personal communication) and Cortland (0.65)
FIBRE_DD = np.geomspace(1, 40, 40)
FIBRE_FIT = 1 - 0.585 * FIBRE_DD ** -0.669
CORTLAND = ([1, 2, 3, 5, 8, 25], [0.65, 0.725, 0.75, 0.80, 0.825, 1.0])


BEND_FACTOR = os.environ.get("BEND_FACTOR")   # override Material.bend_factor (tuning)

def build(key, length):
    spec = PRODUCTS[key][0](length)
    from dataclasses import replace
    if BEND_FACTOR is not None:
        v = float(BEND_FACTOR)
        spec.materials = [replace(m, bend_factor=v) for m in spec.materials]
        spec.material = replace(spec.material, bend_factor=v)
    return spec


def specimen(key):
    d, lay = GEOM[key]
    # the specimen for the largest pin of the full sweep, so that runs over a subset of D/d
    # use the same length and stay comparable (the length changes the result)
    length = bend_length(None, d, max(max(DD), 8.0), lay)
    return build(key, length), d


def smoke(key, dd):
    spec, d = specimen(key)
    print(f"{spec.name}: length {spec.length:.3f} m, D/d {dd}, {len(spec.fibers)} fibers")
    pull = os.environ.get("BEND_PULL")
    res = run_bend(spec, 0.5 * dd * d, MU, pull_substeps=int(pull) if pull else None)
    print(f"peak pin load {res['peak']:.1f} N, elapsed {res['elapsed']:.0f} s, breaks {break_regions(res)}")
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / f"smoke_{key}_{dd:g}.npz", **res)


def run(keys):
    DATA.mkdir(parents=True, exist_ok=True)
    summary = {}
    for key in keys:
        spec, d = specimen(key)
        rows = []
        for seed in SEEDS:
            ten = run_tensile(build(key, spec.length), seed=seed, verbose=False)
            F_t = float(np.max(ten["force"]))
            print(f"== {spec.name} L {spec.length:.3f} m seed {seed}: straight break {F_t:.0f} N "
                  f"({ten['elapsed']:.0f} s)", flush=True)
            for dd in DD:
                res = run_bend(build(key, spec.length), 0.5 * dd * d, MU, seed=seed, verbose=False)
                eff = res["peak"] / (2 * F_t)
                reg = break_regions(res)
                legs = res["legs"][res["phase"] == 1]
                i = int(np.argmax(legs.sum(1)))
                pin_y = float(res["pin_force"][res["phase"] == 1][i][1])
                print(f"-- D/d {dd:4g}: peak {res['peak']:8.0f} N  efficiency {eff:.3f}  "
                      f"legs {legs[i, 0]:.0f}/{legs[i, 1]:.0f} N  pin force {-pin_y:.0f} N  "
                      f"first breaks {reg}  ({res['elapsed']:.0f} s)", flush=True)
                rows.append(dict(seed=seed, dd=dd, peak=res["peak"], straight=F_t, eff=eff, regions=reg))
                tag = os.environ.get("BEND_TAG", "")   # keep tuning runs apart
                np.savez_compressed(DATA / f"{key}{tag}_dd{dd:g}_s{seed}.npz", **res)
        summary[key] = dict(name=spec.name, length=spec.length, mu_pin=MU, rows=rows,
                            bend_factor=spec.material.bend_factor)
        (DATA / os.environ.get("BEND_OUT", "summary.json")).write_text(json.dumps(summary, indent=1))
    plot(summary)


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(WIRE_DD, WIRE_EFF, "k--", lw=1.2, label="wire rope (WRTB / Crosby)")
    ax.plot(FIBRE_DD, FIBRE_FIT, "k:", lw=1.2, label="fibre rope fit (Horigome & Endo 2016)")
    ax.plot(*CORTLAND, "kx", ms=6, label="HMPE sling table (Cortland)")
    ax.errorbar([1.0], [0.55], yerr=[[0.10], [0.10]], fmt="none", ecolor="0.4", capsize=4,
                label="D/d=1 band (Hartter, Samson, Cortland)")
    for key, s in summary.items():
        dd = sorted({r["dd"] for r in s["rows"]})
        m = [np.mean([r["eff"] for r in s["rows"] if r["dd"] == v]) for v in dd]
        ax.plot(dd, m, "o-", lw=1.6, label=f"sim: {s['name']}")
        for r in s["rows"]:
            ax.plot(r["dd"], r["eff"], ".", color=ax.lines[-1].get_color(), alpha=0.5)
    ax.set_xscale("log")
    ax.set_xlabel("D/d (pin diameter / rope diameter)")
    ax.set_ylabel("bend efficiency (U-load / 2 x straight break)")
    ax.set_ylim(0.3, 1.1)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(DOCS / "bend.png", dpi=120)
    print("saved", DOCS / "bend.png")


if __name__ == "__main__":
    wp.config.quiet = True
    wp.init()
    if sys.argv[1] == "smoke":
        smoke(sys.argv[2], float(sys.argv[3]))
    elif sys.argv[1] == "plot":   # merge summaries written by parallel runs (BEND_OUT)
        merged = {}
        for f in sys.argv[2:]:
            merged.update(json.loads((DATA / f).read_text()))
        (DATA / "summary.json").write_text(json.dumps(merged, indent=1))
        plot(merged)
    else:
        run(sys.argv[2:])
