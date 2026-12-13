"""Try rubber hysteresis parameters on the 8 mm shock cord. Each argument is a JSON dict of
overrides for the rubber material, e.g.
  uv run python scripts/tune_shockcord.py '{"E": 2.0e6, "slip_fraction": 0.3, "slip_strain": 0.15}'
Targets: load at 100 % elongation 48-70 N (Marlow), loss ~15 % per cycle to ~100 %
(plausible 10-27 %, docs/notes.md), measured from the internal dissipation (phase 1h).
Env: TUNE_LENGTH (default 0.15), TUNE_CYCLES (default 3).
"""
import dataclasses
import json
import os
import sys

import numpy as np
import warp as wp

from rope_sim.cyclic import cycle_metrics, run_cyclic
from rope_sim.products import shockcord_8mm
from rope_sim.tensile import run_tensile

wp.config.quiet = True
wp.init()
LENGTH = float(os.environ.get("TUNE_LENGTH", 0.15))
CYCLES = int(os.environ.get("TUNE_CYCLES", 3))


def with_rubber(spec, over):
    def swap(m):
        return dataclasses.replace(m, **over) if m is not None and m.name == "rubber" else m
    spec.material = swap(spec.material)
    spec.materials = [swap(m) for m in spec.materials]
    return spec


for arg in sys.argv[1:] or ["{}"]:
    over = json.loads(arg)
    res = run_tensile(with_rubber(shockcord_8mm(LENGTH), over), max_strain=1.3, verbose=False)
    f100 = float(np.interp(1.0, res["strain"], res["force"]))
    cyc = run_cyclic(with_rubber(shockcord_8mm(LENGTH), over), f100, lo=0.03, hi=1.0, cycles=CYCLES,
                     verbose=False)
    rows = cycle_metrics(cyc)
    loss = [r["loss_int"] for r in rows]   # internal dissipation (the loop area is biased)
    loop = [r["loss"] for r in rows]
    print(f"{arg}\n  load at 100 % {f100:5.1f} N  loss per cycle {' '.join(f'{x:.3f}' for x in loss)}  "
          f"mean {np.mean(loss):.3f}  (loop area {' '.join(f'{x:.3f}' for x in loop)})  "
          f"tops {' '.join(f'{r['strain_top']:.2f}' for r in rows)}  "
          f"bottoms {' '.join(f'{r['strain_bottom']:.3f}' for r in rows)}", flush=True)
