"""Try nylon parameters on the 6 mm 3-strand rope: a tensile test (Marlow targets) and a
short bedding-in test (Weller et al. 2015 protocol, 0.4 -> 20 % of the rope's own simulated
break load). Each argument is a JSON dict of Material overrides, e.g.
  uv run python scripts/tune_hysteresis.py '{"E": 4.3e9, "yield_strain": 0.003}'
Targets: break load ~8.34 kN, ~20 % elongation at 50 % of break (Marlow, from 2 % of the peak);
first-load strain range ~11-15 %, bedded strain range ~4 %, Krd ~4.9 (0.45 F% + 1.55 at 20 %),
residual ~6 % (after recovery), loop loss ~10-20 % (docs/literature.md).
Env: TUNE_LENGTH (cyclic specimen, default 0.15), TUNE_TENSILE_LENGTH (default 0.25),
TUNE_CYCLES (default 4), TUNE_SKIP_TENSILE=1 with TUNE_MBL to reuse a break load.
"""
import dataclasses
import json
import os
import sys

import numpy as np
import warp as wp

from rope_sim.cyclic import cycle_metrics, run_cyclic
from rope_sim.products import nylon_3strand_6mm
from rope_sim.tensile import run_tensile

wp.config.quiet = True
wp.init()
LENGTH = float(os.environ.get("TUNE_LENGTH", 0.15))
T_LENGTH = float(os.environ.get("TUNE_TENSILE_LENGTH", 0.25))
CYCLES = int(os.environ.get("TUNE_CYCLES", 4))


def with_material(spec, over):
    def swap(m):
        return dataclasses.replace(m, **over) if m is not None and m.name == "nylon" else m
    spec.material = swap(spec.material)
    spec.materials = [swap(m) for m in spec.materials]
    return spec


def crossing(s, f, level):
    i = int(np.argmax(f >= level))
    return float(np.interp(level, [f[i - 1], f[i]], [s[i - 1], s[i]])) if i > 0 else float(s[0])


for arg in sys.argv[1:] or ["{}"]:
    over = json.loads(arg)
    if os.environ.get("TUNE_SKIP_TENSILE"):
        mbl, tens = float(os.environ["TUNE_MBL"]), ""
    else:
        res = run_tensile(with_material(nylon_3strand_6mm(T_LENGTH), over), verbose=False)
        s, f = res["strain"], res["force"]
        start = int(np.argmax(s >= 0.002))
        s, f = s[start:], f[start:]
        ip = int(np.argmax(f))
        mbl = float(f[ip])
        s0 = crossing(s[:ip + 1], f[:ip + 1], 0.02 * mbl)
        e50 = crossing(s[:ip + 1], f[:ip + 1], 0.5 * mbl) - s0
        tens = f"break {mbl / 1e3:5.2f} kN  elong@50 {100 * e50:5.1f} %  strain@break {100 * (s[ip] - s0):5.1f} %\n  "
    res = run_cyclic(with_material(nylon_3strand_6mm(LENGTH), over), mbl, lo=0.004, hi=0.20,
                     cycles=CYCLES, verbose=False)
    rows = cycle_metrics(res)
    first_lo = res["strain"][np.argmax(res["force"] >= 0.004 * mbl)]
    first, last = rows[0], rows[-1]
    steady = [r["loss"] for r in rows[2:]] or [last["loss"]]
    print(f"{arg}\n  {tens}first range {100 * (first['strain_top'] - first_lo):5.2f} %  "
          f"bedded range {100 * (last['strain_top'] - last['strain_bottom']):5.2f} %  "
          f"Krd {last['krd']:5.2f}  residual {100 * (last['strain_bottom'] - first_lo):5.2f} %  "
          f"loss first {first['loss']:5.2f} steady {np.mean(steady):5.2f}+-{np.std(steady):4.2f}  "
          f"broken {res['n_broken'][-1]}  {res['elapsed']:.0f} s", flush=True)
