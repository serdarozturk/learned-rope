"""Try nylon hysteresis parameters on a short bedding-in test (Weller et al. 2015 protocol,
0.4 -> 20 % MBL). Each argument is a JSON dict of Material overrides, e.g.
  uv run python scripts/tune_hysteresis.py '{"E": 4.3e9, "yield_strain": 0.003}'
Targets (docs/literature.md): first-load strain range ~11-15 %, bedded strain range ~4 %
(Krd law 0.45*F%+1.55 integrated over 0.4-20 % MBL), residual ~6 %, loop loss ~10-20 %.
"""
import dataclasses
import json
import os
import sys

import numpy as np
import warp as wp

from rope_sim.cyclic import cycle_metrics, run_cyclic
from rope_sim.products import nylon_3strand_6mm

wp.config.quiet = True
wp.init()
MBL = float(os.environ.get("TUNE_MBL", 8720.0))
LENGTH = float(os.environ.get("TUNE_LENGTH", 0.15))
CYCLES = int(os.environ.get("TUNE_CYCLES", 4))


def with_material(spec, over):
    def swap(m):
        return dataclasses.replace(m, **over) if m is not None and m.name == "nylon" else m
    spec.material = swap(spec.material)
    spec.materials = [swap(m) for m in spec.materials]
    return spec


for arg in sys.argv[1:] or ["{}"]:
    over = json.loads(arg)
    spec = with_material(nylon_3strand_6mm(LENGTH), over)
    res = run_cyclic(spec, MBL, lo=0.004, hi=0.20, cycles=CYCLES, verbose=False)
    rows = cycle_metrics(res)
    first_lo = res["strain"][np.argmax(res["force"] >= 0.004 * MBL)]
    first = rows[0]
    last = rows[-1]
    steady = [r["loss"] for r in rows[2:]] or [last["loss"]]
    print(f"{arg}\n  first range {100 * (first['strain_top'] - first_lo):5.2f} %  "
          f"bedded range {100 * (last['strain_top'] - last['strain_bottom']):5.2f} %  "
          f"Krd {last['krd']:5.2f}  residual {100 * (last['strain_bottom'] - first_lo):5.2f} %  "
          f"loss first {first['loss']:5.2f} steady {np.mean(steady):5.2f}+-{np.std(steady):4.2f}  "
          f"broken {res['n_broken'][-1]}  {res['elapsed']:.0f} s", flush=True)
