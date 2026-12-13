"""Plot the slab force-strain records of pilot runs (data check).
  uv run python scripts/pilot_inspect.py elastic_00 elastic_01 ...
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
names = sys.argv[1:] or ["elastic_00"]
fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 3.8), squeeze=False)
for ax, name in zip(axes[0], names):
    z = np.load(ROOT / "ml" / "data" / "pilot" / f"{name}.npz")
    nb = z["n_broken"]
    stop = int(np.argmax(nb > 0)) if nb.any() else len(nb)
    mbl = float(z["mbl"])
    e, F = z["slab_eps"][:stop], z["slab_F"][:stop] / mbl
    for j in range(e.shape[1]):
        ax.plot(100 * e[:, j], F[:, j], lw=0.7, label=f"slab {j}")
    ax.plot(100 * z["strain"][:stop], z["force"][:stop] / mbl, "k--", lw=1, label="clamp")
    ax.set_title(f"{name} (to first break, {stop} frames)")
    ax.set_xlabel("strain %")
    ax.set_ylabel("force / break load")
    ax.legend(fontsize=6)
    print(name, "frames", stop, "slab strain range", np.round(e.min(0), 3), np.round(e.max(0), 3))
fig.tight_layout()
out = ROOT / "ml" / "data" / "pilot_inspect.png"
fig.savefig(out, dpi=100)
print("wrote", out)
