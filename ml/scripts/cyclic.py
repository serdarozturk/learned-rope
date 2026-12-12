"""Bedding-in cycles of the calibrated 6 mm nylon rope, as in Weller et al. 2015
(10 cycles 0.4 -> 20 % MBL). Saves ml/data/cyclic/<name>.npz, docs/cyclic.png and
prints per-cycle metrics.

Env: CYC_LENGTH (m, default 0.25), CYC_CYCLES (default 10), CYC_HI (default 0.20).
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import warp as wp

from rope_sim.cyclic import cycle_metrics, run_cyclic
from rope_sim.products import PRODUCTS

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "ml" / "data" / "cyclic"
DOCS = ROOT / "docs"

wp.config.quiet = True
wp.init()

length = float(os.environ.get("CYC_LENGTH", 0.25))
cycles = int(os.environ.get("CYC_CYCLES", 10))
hi = float(os.environ.get("CYC_HI", 0.20))
name = os.environ.get("CYC_ROPE", "rope3")

# MBL = this simulator's own break load for the product (docs/calibration.md), so the load
# levels are the same fractions of break load as in the experiment.
summary = json.loads((ROOT / "ml" / "data" / "calibration" / "summary.json").read_text())
mbl = summary[name]["peak_kN"] * 1e3
builder, target = PRODUCTS[name]
spec = builder(length)
print(f"== {spec.name}: MBL(sim) {mbl / 1e3:.2f} kN, {cycles} cycles 0.4-{hi * 100:.0f} % MBL")
res = run_cyclic(spec, mbl, lo=0.004, hi=hi, cycles=cycles)
DATA.mkdir(parents=True, exist_ok=True)
np.savez_compressed(DATA / f"{name}.npz", **{k: v for k, v in res.items() if not isinstance(v, str)})

rows = cycle_metrics(res)
print(f"{'cyc':>3} {'top %':>7} {'bottom %':>8} {'Krd':>6} {'loss':>6}")
for r in rows:
    print(f"{r['cycle']:3d} {100 * r['strain_top']:7.2f} {100 * r['strain_bottom']:8.2f} "
          f"{r['krd']:6.2f} {r['loss']:6.2f}")
first_lo = res["strain"][np.argmax(res["force"] >= 0.004 * mbl)]
print(f"residual strain after cycling (from first 0.4 % MBL point): "
      f"{100 * (rows[-1]['strain_bottom'] - first_lo):.2f} %; mean plastic strain "
      f"{100 * res['eps_p_mean'][-1]:.3f} %; broken segments {res['n_broken'][-1]}; "
      f"{res['elapsed']:.0f} s")
(DATA / f"{name}_metrics.json").write_text(json.dumps(dict(rows=rows, first_lo=float(first_lo)), indent=1))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
cmap = plt.get_cmap("viridis")
nc = res["cycle"].max() + 1
for c in range(nc):
    m = res["cycle"] == c
    ax[0].plot(100 * res["strain"][m], 100 * res["force"][m] / mbl, color=cmap(c / max(nc - 1, 1)), lw=1)
ax[0].set_xlabel("strain (%)")
ax[0].set_ylabel("load (% of break load)")
ax[0].set_title(f"{spec.name}: {cycles} cycles 0.4-{hi * 100:.0f} % MBL (colour = cycle)")
ax[0].grid(alpha=0.3)
cyc = [r["cycle"] for r in rows]
ax[1].plot(cyc, [r["krd"] for r in rows], "o-", label="secant stiffness Krd (EA/MBL)")
ax[1].plot(cyc, [10 * r["loss"] for r in rows], "s-", label="10 x loop / loading work")
ax[1].set_xlabel("cycle")
ax[1].legend()
ax[1].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(DOCS / "cyclic.png", dpi=120)
print("saved", DOCS / "cyclic.png")
