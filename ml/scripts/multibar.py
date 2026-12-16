"""Rope over two bars: same-direction against reverse (S) bending, and the checks first.

  uv run python scripts/multibar.py geometry          # path maths only, no simulation
  uv run python scripts/multibar.py check steel       # 1 pin 180 deg against bend.py; capstan
  uv run python scripts/multibar.py run steel rope3   # strength: 1 bar, U and S at two gaps
  MB_DD=2  MB_SEEDS=0,1,2  MB_GAPS=0.25,1 (lay lengths)  MB_MU=0.2
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bend import GEOM  # noqa: E402

from rope_sim.bend import run_bend  # noqa: E402
from rope_sim.pins import PinPath, curve_point, curve_start, first_breaks, path_length, run_pins  # noqa: E402
from rope_sim.products import PRODUCTS  # noqa: E402
from rope_sim.tensile import run_tensile  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "multibar"
DD = float(os.environ.get("MB_DD", "2"))
SEEDS = [int(v) for v in os.environ.get("MB_SEEDS", "0").split(",")]
GAPS = [float(v) for v in os.environ.get("MB_GAPS", "0.25,1").split(",")]
MU = float(os.environ.get("MB_MU", "0.2"))
Q = 0.5 * np.pi


def paths(key):
    d, lay = GEOM[key]
    R = 0.5 * DD * d
    out = {"one90": PinPath(R, (Q,))}
    for g in GAPS:
        out[f"same_g{g:g}"] = PinPath(R, (Q, Q), (g * lay,))
        out[f"reverse_g{g:g}"] = PinPath(R, (Q, -Q), (g * lay,))
    return out


def geometry():
    """End directions, arc radius and pin contact of the ideal curves."""
    for key in GEOM:
        d, lay = GEOM[key]
        for name, p in paths(key).items():
            L = path_length(p, d, lay)
            c = p.build(L, d, 0.02 * d)
            st = curve_start(c["s"], c["kappa"])
            ss = np.linspace(0, L, 4001)
            pts = np.array([curve_point(s, c["s"], c["kappa"], st) for s in ss])
            seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1).sum()
            clear = []
            for m, sg in zip(c["mids"], c["signs"]):
                y, z, a = curve_point(m, c["s"], c["kappa"], st)
                ctr = np.array([y + sg * c["Rc"] * np.cos(a), z - sg * c["Rc"] * np.sin(a)])
                clear.append(np.linalg.norm(pts[:, :2] - ctr, axis=1).min() - p.pin_radius - 0.5 * d)
            assert abs(seg - L) < 1e-5 * L and min(clear) > 0, (key, name, seg, L, clear)
            print(f"{key:6s} {name:14s} L {L:.3f} m  ends {np.degrees(pts[0, 2]):6.1f} {np.degrees(pts[-1, 2]):6.1f} deg"
                  f"  clearance " + " ".join(f"{1e3 * v:.3f}" for v in clear) + " mm")


def check(key):
    """1. One pin, 180 deg: same strength as bend.py, which bends towards -y (here angle -pi).
    Both directions are run: they bring other wires onto the pin, a measure of the scatter.
    2. Capstan: one clamp held, the rope slides over the pins; T1/T0 against e^(mu theta)."""
    d, lay = GEOM[key]
    build = PRODUCTS[key][0]
    R = 0.5 * DD * d
    L = path_length(PinPath(R, (np.pi,)), d, lay)
    rows = []
    for seed in SEEDS:
        a = run_bend(build(L), R, MU, seed=seed, verbose=False)
        m, p = (run_pins(build(L), PinPath(R, (s * np.pi,)), MU, seed=seed, verbose=False) for s in (-1, 1))
        rows.append([0.5 * a["peak"], m["peak"], p["peak"]])
        print(f"180 deg, seed {seed}: N/leg bend.py {rows[-1][0]:.0f}  pins.py -180 {rows[-1][1]:.0f} {first_breaks(m)}"
              f"  +180 {rows[-1][2]:.0f} {first_breaks(p)}  ({a['elapsed'] + m['elapsed'] + p['elapsed']:.0f} s)",
              flush=True)
    r = np.array(rows)
    print("mean " + " / ".join(f"{v:.0f}" for v in r.mean(0)) + "  std " + " / ".join(f"{v:.0f}" for v in r.std(0))
          + f"  ratio {r[:, 1:].mean() / r[:, 0].mean():.3f}", flush=True)
    for name in ("one90", f"same_g{GAPS[-1]:g}", f"reverse_g{GAPS[-1]:g}"):
        q = paths(key)[name]
        c = run_pins(build(path_length(q, d, lay)), q, MU, pull="one", verbose=False)
        k = np.where((c["phase"] == 1) & (c["n_broken"] == 0))[0]
        sp = c["spans"][k]
        tot = float(np.sum(np.abs(q.angles)))
        # the wrap itself leaves some tension, so read by clamp travel, not by load
        idx = [int(f * (len(k) - 1)) for f in (0, 0.25, 0.5, 0.75, 1)]
        print(f"capstan {name}: T1 kN " + " ".join(f"{1e-3 * sp[i, -1]:.2f}" for i in idx)
              + "  T1/T0 " + " ".join(f"{sp[i, -1] / max(sp[i, 0], 1e-9):.3f}" for i in idx)
              + f"  e^(mu theta) {np.exp(MU * tot):.3f}  ({c['elapsed']:.0f} s)", flush=True)

def run(keys):
    DATA.mkdir(parents=True, exist_ok=True)
    for key in keys:
        d, lay = GEOM[key]
        build = PRODUCTS[key][0]
        ps = paths(key)
        L = max(path_length(p, d, lay) for p in ps.values())   # one length for all: it changes the result
        rows = []
        for seed in SEEDS:
            F = float(run_tensile(build(L), seed=seed, verbose=False, stop_frac=0.7)["force"].max())
            print(f"== {key} L {L:.3f} m D/d {DD:g} seed {seed}: straight {F:.0f} N  {time.strftime('%H:%M')}", flush=True)
            for name, p in ps.items():
                r = run_pins(build(L), p, MU, seed=seed, verbose=False)
                legs = r["spans"][:, [0, -1]].mean(1)
                i = int(np.argmax(legs))
                # load when the first wire breaks: far less sensitive than the peak to how the
                # rope was laid on the pin (notes, "Several bars")
                nb = r["n_broken"] > 0
                first = float(legs[: int(np.argmax(nb)) + 1].max()) if nb.any() else float("nan")
                rows.append(dict(seed=seed, config=name, straight=F, peak=r["peak"], eff=r["peak"] / F, first=first / F,
                                 spans=r["spans"][i].tolist(), breaks=first_breaks(r)))
                print(f"-- {name:14s} efficiency {r['peak'] / F:.3f}  first break {first / F:.3f}  spans "
                      + "/".join(f"{v:.0f}" for v in r["spans"][i]) + f" N  first breaks {first_breaks(r)}  "
                      f"({r['elapsed']:.0f} s)", flush=True)
                np.savez_compressed(DATA / f"{key}_dd{DD:g}_{name}_s{seed}.npz", **r)
            (DATA / f"{key}_dd{DD:g}.json").write_text(json.dumps(dict(length=L, mu=MU, dd=DD, rows=rows), indent=1))
        for what in ("eff", "first"):
            v = {n: [r[what] for r in rows if r["config"] == n] for n in ps}
            print(f"== {key} {what} mean (std): " + "  ".join(
                f"{n} {np.mean(q):.3f} ({np.std(q):.3f})" for n, q in v.items()), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "geometry":
        geometry()
    else:
        wp.config.quiet = True
        wp.init()
        if sys.argv[1] == "check":
            for k in sys.argv[2:]:
                check(k)
        else:
            run(sys.argv[2:])
