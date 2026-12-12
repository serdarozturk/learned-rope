"""Run tensile tests for the rope types, save data and a force-strain plot.

  uv run python scripts/tensile.py [steel rope3 braid elastic]
"""
import os
import sys
from pathlib import Path

import numpy as np
import warp as wp

from rope_sim.geometry import ROPES
from rope_sim.tensile import run_tensile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "tensile"
DOCS = ROOT.parent / "docs"


def main():
    wp.config.quiet = True
    wp.init()
    names = sys.argv[1:] or list(ROPES)
    DATA.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in names:
        spec = ROPES[name]()
        print(f"== {spec.name}: {len(spec.fibers)} fibers, material {spec.material.name}")
        res = run_tensile(spec, iterations=int(os.environ.get("ROPE_ITERS", "1")),
                          seed=int(os.environ.get("ROPE_SEED", "0")))
        np.savez_compressed(DATA / f"{name}.npz", **res)
        f = res["force"]
        i = int(np.argmax(f))
        # initial stiffness from the first 20% of the curve before the peak
        k = max(3, i // 5)
        slope = np.polyfit(res["strain"][:k], f[:k], 1)[0]
        print(f"   peak {f[i]:.1f} N at strain {res['strain'][i]:.4f}; initial EA {slope:.4g} N; "
              f"broken segments {res['n_broken'][-1]}; {res['elapsed']:.1f} s; mass scale {res['mass_scale']:.3g}")
        results[name] = res

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(results), figsize=(4.2 * len(results), 3.6))
    axes = np.atleast_1d(axes)
    for ax, (name, res) in zip(axes, results.items()):
        ax.plot(res["strain"] * 100, res["force"], lw=1.6)
        ax.set_title(str(res["name"]))
        ax.set_xlabel("strain (%)")
        ax.set_ylabel("force (N)")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    DOCS.mkdir(exist_ok=True)
    fig.savefig(DOCS / "tensile.png", dpi=120)
    print("saved", DOCS / "tensile.png")


if __name__ == "__main__":
    main()
