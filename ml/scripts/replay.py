"""Fibre-level pulls of the four products, recorded for the demo's "Fibre simulation" scene.

  uv run python scripts/replay.py [steel rope3 braid elastic]     # pull and export
  uv run python scripts/replay.py export [...]                    # export again from ml/data/replay

The ropes are the ones the learned model was trained on (rope_sim/products.py) with the same solver
settings, so the loads here and in the demo's other scenes belong to the same ropes. Nylon, polyester
and steel are pulled until they break; the shock cord stops at 175 % stretch, because beyond that its
pulls break at the clamp (docs/notes.md, "Shock cord past sheath lock, iterations with float64").

Writes public/tensile/<name>.json (curve, topology, the frame each piece breaks in) and <name>.bin:
float32 positions [frames][particles][3], metres, the rope along z.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "replay"
OUT = ROOT.parent / "public" / "tensile"
LENGTH = 0.15
FRAMES = {"elastic": 90}
MAX_FRAMES = 150
STOP = {"elastic": 1.75}


def pull(name):
    import warp as wp

    from rope_sim.products import PRODUCTS
    from rope_sim.tensile import run_tensile
    wp.config.quiet = True
    wp.init()
    res = run_tensile(PRODUCTS[name][0](LENGTH), verbose=False, stop_frac=0.2, stop_strain=STOP.get(name))
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / f"{name}.npz", **res)
    print(f"{name}: {len(res['force'])} frames in {res['elapsed']:.0f} s", flush=True)


def export(name):
    d = np.load(DATA / f"{name}.npz")
    n = len(d["force"])
    idx = np.unique(np.linspace(0, n - 1, min(n, FRAMES.get(name, MAX_FRAMES))).round().astype(int))
    x = d["x"][idx].astype("<f4")
    broken = d["broken"][idx].astype(bool)
    # the load over five sections (the clamp's reading is noisy, tensile.py AVG_PLANES)
    force = np.convolve(d["section_force_avg"], np.ones(5) / 5, mode="same")
    force[[0, 1, -2, -1]] = d["section_force_avg"][[0, 1, -2, -1]]
    meta = dict(
        name=str(d["name"]), material=str(d["material"]), gauge=float(d["gauge"]),
        frames=len(idx), particles=int(x.shape[1]), segments=int(broken.shape[1]),
        peak=float(force.max()), strain=d["strain"][idx].round(5).tolist(), force=force[idx].round(1).tolist(),
        broken_at=np.where(broken.any(0), broken.argmax(0), -1).tolist(),
        p0=d["p0"].tolist(), p1=d["p1"].tolist(),
        radius=d["radius"].round(7).tolist(), break_strain=d["break_strain"].round(5).tolist(),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(meta, separators=(",", ":")))
    (OUT / f"{name}.bin").write_bytes(x.tobytes())
    i = int(force.argmax())
    print(f"{name}: {len(idx)} of {n} frames, {x.nbytes / 1e6:.1f} MB, largest load {force[i]:.0f} N at "
          f"{100 * d['strain'][i]:.1f} %, {int(broken[-1].sum())} pieces broken at the end", flush=True)


def main():
    args = sys.argv[1:]
    only = args[:1] == ["export"]
    names = args[only:] or ["steel", "rope3", "braid", "elastic"]
    for name in names:
        if not only:
            pull(name)
        export(name)
    (OUT / "index.json").write_text(json.dumps([n for n in ("rope3", "braid", "steel", "elastic")
                                                if (OUT / f"{n}.json").exists()]))


if __name__ == "__main__":
    main()
