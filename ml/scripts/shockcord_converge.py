"""Shock cord past sheath lock: does the pull converge with solver iterations? (open item 1)

8 mm, 0.25 m, float64 positions. Up to 120 % strain 4 iterations are converged (sections within
~4 % of 16 iterations to 100 %, clamp and sections within ~6 % to ~170 %; notes "Shock cord
closed with a known gap"), so one run at 4 iterations goes to 120 % and every run starts from
its state there; only lock-up and break are run at 4 / 8 / 16 / 32 iterations. Each run saves
its state every 25 frames and continues from it when started again, so the set can be stopped
(e.g. at night) and resumed.

  uv run python scripts/shockcord_converge.py warm          # 4 iterations up to 120 %
  uv run python scripts/shockcord_converge.py run 16        # from the warm state to the break
  uv run python scripts/shockcord_converge.py report        # table of the finished runs
Files in ml/data/shockcord_converge/ (warm.npz, it<N>.npz checkpoints, it<N>.json results).
"""
import json
import sys
from pathlib import Path

import numpy as np
import warp as wp

from rope_sim.products import shockcord
from rope_sim.tensile import run_tensile

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "ml" / "data" / "shockcord_converge"
LENGTH, D_MM, WARM_STRAIN = 0.25, 8, 1.2
# Robline break for 8 mm (notes "Shock cord past sheath lock")
ROBLINE_KN = 1.11
PROBE = (1.4, 1.6, 1.8, 2.0, 2.2)


def warm():
    res = run_tensile(shockcord(LENGTH, D_MM), iterations=4, checkpoint=DIR / "warm.npz",
                      stop_strain=WARM_STRAIN, light=True)
    print("warm state at strain", res["strain"][-1], "elapsed", round(res["elapsed"]), "s", flush=True)


def run(it):
    warm_path = DIR / "warm.npz"
    if not warm_path.exists():
        sys.exit("no warm state: run `warm` first")
    res = run_tensile(shockcord(LENGTH, D_MM), iterations=it, checkpoint=DIR / f"it{it}.npz",
                      resume_from=warm_path, light=True, stop_frac=0.3)
    s, f = res["strain"], res["force"]
    sec = np.convolve(res["section_force_avg"], np.ones(5) / 5, mode="same")
    k = int(np.argmax(sec))
    out = dict(iterations=it, peak_sections_kN=float(sec.max() / 1e3), peak_clamp_kN=float(f.max() / 1e3),
               strain_at_peak=float(s[k]), last_strain=float(s[-1]), broken=int(res["n_broken"][-1]),
               probes={str(p): dict(sections_N=float(np.interp(p, s, sec)), clamp_N=float(np.interp(p, s, f)))
                       for p in PROBE if p <= s[-1]},
               elapsed_s=float(res["elapsed"]))
    np.savez_compressed(DIR / f"it{it}_curve.npz", strain=s, clamp=f, sections=sec, n_broken=res["n_broken"])
    (DIR / f"it{it}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)


def report():
    rows = [json.loads(p.read_text()) for p in sorted(DIR.glob("it*.json"))]
    rows.sort(key=lambda r: r["iterations"])
    print(f"| iterations | break sections kN | break clamp kN | strain at break | "
          + " | ".join(f"sections / clamp at {p}" for p in PROBE) + " |")
    for r in rows:
        pr = " | ".join(f"{r['probes'][str(p)]['sections_N']:.0f} / {r['probes'][str(p)]['clamp_N']:.0f}"
                        if str(p) in r["probes"] else "-" for p in PROBE)
        print(f"| {r['iterations']} | {r['peak_sections_kN']:.2f} | {r['peak_clamp_kN']:.2f} | "
              f"{r['strain_at_peak']:.2f} | {pr} |")
    print(f"Robline 8 mm break: {ROBLINE_KN} kN")


def main():
    wp.config.quiet = True
    wp.init()
    DIR.mkdir(parents=True, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "warm":
        warm()
    elif cmd == "run":
        run(int(sys.argv[2]))
    else:
        report()


if __name__ == "__main__":
    main()
