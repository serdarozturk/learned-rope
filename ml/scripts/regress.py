"""Fast regression set: run before a physics change is accepted, so that fixing one rope
does not quietly break another. ~30 min on the RTX 4060 Ti.

  uv run python scripts/regress.py baseline     # store ml/regress_baseline.json
  uv run python scripts/regress.py [check]      # compare with the baseline
  uv run python scripts/regress.py check steel_straight nylon_bend_dd2   # a subset

Runs are not bit-reproducible (float atomics in the contact solve; notes, "Cut tests at
the QS speed"). Steel repeats, but fracture amplifies the noise in the fiber ropes: the same
seed and code gave 9.13 and 8.39 kN for the polyester. Those checks use the mean of three
seeds; one seed flagged changes that were not there (notes, "Float32 positions"). A check
that moves beyond its tolerance is reported as CHANGED: either the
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
SEEDS = (0, 1, 2)   # for the noisy checks


def mean(fn, seeds=SEEDS):
    """Mean of each value over the seeds."""
    runs = [fn(s) for s in seeds]
    print("        " + "; ".join("  ".join(f"{k} {v:.4g}" for k, v in r.items()) for r in runs), flush=True)
    return {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}


def straight(key, seed=0):
    build, target = PRODUCTS[key]
    # shock cord: only the load at 100 % is checked
    kw = dict(max_strain=1.05) if target.load_at_elongation else dict(stop_frac=0.7)
    ev = evaluate(run_tensile(build(CAL_LENGTH), seed=seed, verbose=False, **kw), target)
    out = {"peak_kN": ev["peak_kN"]}
    if key == "rope3":
        out["elong_at_50pct"] = ev["elongation"]["0.5"]
    if target.load_at_elongation:
        out = {"load_at_100_N": ev["load_at_1"], "load_at_100_clamp_N": ev["load_at_1_clamp"]}
    return out


def cut_steel():
    build = PRODUCTS["steel"][0]
    F0 = float(run_tensile(build(0.30), seed=0, verbose=False, stop_frac=0.7)["force"].max())
    F = float(run_tensile(build(0.30), seed=0, verbose=False, stop_frac=0.7, prepare=cut_fibers([1]))["force"].max())
    return {"residual_1_outer_wire": F / F0}


def bend(key, dd, seed=0):
    spec, d = specimen(key)
    F_t = float(run_tensile(PRODUCTS[key][0](spec.length), seed=seed, verbose=False, stop_frac=0.7)["force"].max())
    res = run_bend(PRODUCTS[key][0](spec.length), 0.5 * dd * d, MU, seed=seed, verbose=False)
    return {"efficiency": res["peak"] / (2 * F_t)}


# name -> (function, {value: tolerance}); relative tolerance for loads, absolute for ratios
CHECKS = {
    "steel_straight": (lambda: straight("steel"), {"peak_kN": ("rel", 0.04)}),
    "polyester_straight": (lambda: mean(lambda s: straight("braid", s)), {"peak_kN": ("rel", 0.06)}),
    "nylon_straight": (lambda: mean(lambda s: straight("rope3", s)), {"peak_kN": ("rel", 0.05),
                                                   "elong_at_50pct": ("abs", 0.015)}),
    "shockcord8_straight": (lambda: straight("elastic"), {"load_at_100_N": ("rel", 0.08),
                                                          "load_at_100_clamp_N": ("rel", 0.08)}),
    "steel_cut": (cut_steel, {"residual_1_outer_wire": ("abs", 0.04)}),
    "steel_bend_dd2": (lambda: bend("steel", 2), {"efficiency": ("abs", 0.06)}),
    "nylon_bend_dd2": (lambda: mean(lambda s: bend("rope3", 2, s)), {"efficiency": ("abs", 0.08)}),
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
