"""Try polyester core-yarn parameters on the 8 mm 8-plait (open item 12): a tensile test
(Marlow targets, bedded-in elongation read from 2 % of the peak) and a first loading to 35 % of
the break load and back (Feng et al. 2024, new 12-strand polyester sub-rope: 4.86 % at 35 %
MBS from 1 % MBS, 2.53 % left at 1 % MBS after a 3 h hold; the hold adds creep, which the sim
does not have). Each argument is a JSON dict of overrides of the core material ("polyester"),
e.g.  uv run python scripts/tune_polyester.py '{"yield_strain": 0.005, "tangent_ratio": 0.5}'
Env: TUNE_LENGTH (cyclic specimen, default 0.15), TUNE_TENSILE_LENGTH (default 0.25),
TUNE_CYCLES (default 3), TUNE_HI (default 0.35), TUNE_SKIP_TENSILE=1 with TUNE_MBL.
"""
import dataclasses
import json
import os
import sys

import numpy as np
import warp as wp

from rope_sim.cyclic import cycle_metrics, run_cyclic
from rope_sim.products import polyester_8plait_8mm
from rope_sim.tensile import run_tensile

wp.config.quiet = True
wp.init()
LENGTH = float(os.environ.get("TUNE_LENGTH", 0.15))
T_LENGTH = float(os.environ.get("TUNE_TENSILE_LENGTH", 0.25))
CYCLES = int(os.environ.get("TUNE_CYCLES", 3))
HI = float(os.environ.get("TUNE_HI", 0.35))


def with_material(spec, over):
    def swap(m):
        return dataclasses.replace(m, **over) if m is not None and m.name == "polyester" else m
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
        res = run_tensile(with_material(polyester_8plait_8mm(T_LENGTH), over), verbose=False)
        s, f = res["strain"], res["force"]
        start = int(np.argmax(s >= 0.002))
        s, f = s[start:], f[start:]
        ip = int(np.argmax(f))
        mbl = float(f[ip])
        s0 = crossing(s[:ip + 1], f[:ip + 1], 0.02 * mbl)
        e10, e20, e35 = (crossing(s[:ip + 1], f[:ip + 1], q * mbl) - s0 for q in (0.1, 0.2, 0.35))
        tens = (f"break {mbl / 1e3:5.2f} kN  elong@10 {100 * e10:4.1f} %  @20 {100 * e20:4.1f} %  "
                f"@35 {100 * e35:4.1f} %  at break {100 * (s[ip] - s0):5.1f} %\n  ")
    res = run_cyclic(with_material(polyester_8plait_8mm(LENGTH), over), mbl, lo=0.01, hi=HI,
                     cycles=CYCLES, verbose=False)
    rows = cycle_metrics(res)
    first_lo = res["strain"][np.argmax(res["force"] >= 0.01 * mbl)]
    first, last = rows[0], rows[-1]
    print(f"{arg}\n  {tens}first: top {100 * (first['strain_top'] - first_lo):5.2f} %  "
          f"left at 1 % {100 * (first['strain_bottom'] - first_lo):5.2f} %  "
          f"loss {first['loss']:4.2f} (int {first.get('loss_int', np.nan):4.2f})  |  "
          f"last: range {100 * (last['strain_top'] - last['strain_bottom']):5.2f} %  "
          f"loss {last['loss']:4.2f} (int {last.get('loss_int', np.nan):4.2f})  "
          f"broken {res['n_broken'][-1]}  {res['elapsed']:.0f} s", flush=True)
