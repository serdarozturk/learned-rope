"""Where along the gauge length did fibers break first? (0 = bottom clamp, 1 = top clamp)"""
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data" / "tensile"

for f in sorted(DATA.glob("*.npz")) if len(sys.argv) < 2 else [DATA / f"{n}.npz" for n in sys.argv[1:]]:
    d = np.load(f)
    bt = d["break_time"]
    x0 = d["x"][0]
    z = 0.5 * (x0[d["p0"], 2] + x0[d["p1"], 2])
    zmin, zmax = z.min(), z.max()
    clamp = 3e-3
    u = (z - (zmin + clamp)) / ((zmax - clamp) - (zmin + clamp))
    order = np.argsort(np.where(bt >= 0, bt, np.inf))
    first = [i for i in order if bt[i] >= 0]
    us = u[first]
    near = np.mean((us < 0.1) | (us > 0.9)) if len(us) else 0
    print(f"{f.stem:8s} breaks {len(us):3d}  first 8 at u = {np.round(us[:8], 2).tolist()}  "
          f"share within 10% of a clamp: {near:.0%}")
