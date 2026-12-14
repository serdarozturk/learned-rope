"""Fast regression set: run before a physics change is accepted, so that fixing one rope
does not quietly break another. One seed per check, ~20-25 min on the RTX 4060 Ti.

  uv run python scripts/regress.py baseline     # store ml/regress_baseline.json
  uv run python scripts/regress.py [check]      # compare with the baseline
  uv run python scripts/regress.py check steel_straight nylon_bend_dd2   # a subset

Runs are not bit-reproducible (float atomics in the contact solve; notes, "Cut tests at
the QS speed"): the same seed repeats within ~1-3 %, so every value has a tolerance a bit
above that. A check that moves beyond its tolerance is reported as CHANGED: either the
change was meant to move it (say so in the notes) or it broke something.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bend import MU, specimen  # noqa: E402  (scripts/bend.py: same specimen as the sweeps)
from calibrate import evaluate  # noqa: E402

from rope_sim.bend import run_bend  # noqa: E402
from rope_sim.damage import cut_fibers  # noqa: E402
from rope_sim.products import PRODUCTS  # noqa: E402
from rope_sim.tensile import run_tensile  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "regress_baseline.json"
CAL_LENGTH = 0.25


def straight(key):
    build, target = PRODUCTS[key]
    ev = evaluate(run_tensile(build(CAL_LENGTH), seed=0, verbose=False), target)
    out = {"peak_kN": ev["peak_kN"]}
    if key == "rope3":
        out["elong_at_50pct"] = ev["elongation"]["0.5"]
    if target.load_at_elongation:
        out = {"load_at_100_N": ev["load_at_1"], "load_at_100_clamp_N": ev["load_at_1_clamp"]}
    return out


def cut_steel():
    build = PRODUCTS["steel"][0]
    F0 = float(run_tensile(build(0.30), seed=0, verbose=False)["force"].max())
    F = float(run_tensile(build(0.30), seed=0, verbose=False, prepare=cut_fibers([1]))["force"].max())
    return {"residual_1_outer_wire": F / F0}


def bend(key, dd):
    spec, d = specimen(key)
    F_t = float(run_tensile(PRODUCTS[key][0](spec.length), seed=0, verbose=False)["force"].max())
    res = run_bend(PRODUCTS[key][0](spec.length), 0.5 * dd * d, MU, seed=0, verbose=False)
    return {"efficiency": res["peak"] / (2 * F_t)}


# name -> (function, {value: tolerance}); relative tolerance for loads, absolute for ratios
CHECKS = {
    "steel_straight": (lambda: straight("steel"), {"peak_kN": ("rel", 0.04)}),
    "polyester_straight": (lambda: straight("braid"), {"peak_kN": ("rel", 0.06)}),
    "nylon_straight": (lambda: straight("rope3"), {"peak_kN": ("rel", 0.05),
                                                   "elong_at_50pct": ("abs", 0.015)}),
    "shockcord8_straight": (lambda: straight("elastic"), {"load_at_100_N": ("rel", 0.08),
                                                          "load_at_100_clamp_N": ("rel", 0.08)}),
    "steel_cut": (cut_steel, {"residual_1_outer_wire": ("abs", 0.04)}),
    "steel_bend_dd2": (lambda: bend("steel", 2), {"efficiency": ("abs", 0.06)}),
    "nylon_bend_dd2": (lambda: bend("rope3", 2), {"efficiency": ("abs", 0.08)}),
}


def main():
    wp.config.quiet = True
    wp.init()
    args = sys.argv[1:]
    mode = args.pop(0) if args and args[0] in ("baseline", "check") else "check"
    names = args or list(CHECKS)
    base = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    if mode == "check" and not base:
        sys.exit("no baseline: run `regress.py baseline` first")
    changed = []
    for name in names:
        fn, tols = CHECKS[name]
        t0 = time.time()
        vals = fn()
        dt = time.time() - t0
        if mode == "baseline":
            base[name] = vals
            print(f"{name:22s} " + "  ".join(f"{k} {v:.4g}" for k, v in vals.items()) + f"  ({dt:.0f} s)",
                  flush=True)
            continue
        for k, (kind, tol) in tols.items():
            ref, v = base[name][k], vals[k]
            dev = (v - ref) / ref if kind == "rel" else v - ref
            ok = abs(dev) <= tol
            if not ok:
                changed.append(f"{name}.{k}")
            dev_s = f"{100 * dev:+.1f} %" if kind == "rel" else f"{dev:+.3f}"
            print(f"{'ok     ' if ok else 'CHANGED'} {name:22s} {k:22s} {v:9.4g} (baseline {ref:.4g}, "
                  f"{dev_s}, tolerance {100 * tol if kind == 'rel' else tol:g}{' %' if kind == 'rel' else ''})"
                  f"  ({dt:.0f} s)", flush=True)
    if mode == "baseline":
        BASELINE.write_text(json.dumps(base, indent=1))
        print(f"baseline written: {BASELINE}")
    else:
        print("all within tolerance" if not changed else "CHANGED: " + ", ".join(changed))


if __name__ == "__main__":
    main()
