"""Pilot training data (phase 2-pilot): rope-level slab samples from fiber-level load
protocols, axial loading only (no bending, contact with obstacles or rate effects).

Each run: the specimen is cycled in load control between random upper and lower loads, then
pulled to failure; every frame the slab probe records the slab strains and forces.
  uv run python scripts/pilot_data.py validate           # slab forces vs clamp force
  uv run python scripts/pilot_data.py gen [products...]  # write ml/data/pilot/*.npz
Env: PILOT_RUNS (runs per product, default 6; run 0 is a plain tensile test).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

from rope_sim.homogenize import SlabProbe
from rope_sim.products import guy_strand_5mm, nylon_3strand_6mm, polyester_8plait_8mm, shockcord_8mm
from rope_sim.solver import RopeSim, SimConfig

OUT = Path(__file__).resolve().parents[1] / "data" / "pilot"
LENGTH = 0.15
# key: builder, diameter (m), reference break load (N), range of upper loads (fraction of it)
PRODUCTS = {
    "rope3": (nylon_3strand_6mm, 6e-3, 8340.0, (0.05, 0.7)),
    "braid": (polyester_8plait_8mm, 8e-3, 8700.0, (0.05, 0.7)),
    "steel": (guy_strand_5mm, 5e-3, 22500.0, (0.05, 0.7)),
    "elastic": (shockcord_8mm, 8e-3, 3200.0, (0.005, 0.3)),
}


def run_protocol(spec, mbl, targets, seed, slab_len, substeps=100, max_frames=8000, verbose=False):
    """targets: load fractions [hi1, lo1, hi2, lo2, ...]; afterwards pull to failure."""
    cfg = SimConfig(seed=seed)
    sim = RopeSim(spec, cfg)
    gauge = spec.length - 2 * cfg.clamp_len
    max_strain = spec.max_strain or 6.0 * spec.material.break_strain
    speed = max_strain * gauge / (96000 * cfg.dt)
    sim.pull_gauge = gauge
    probe = SlabProbe(sim, slab_len)
    rec = dict(strain=[], force=[], direction=[], slab_eps=[], slab_F=[], cut_F=[], n_broken=[])
    direction, ti, peak, below = 1, 0, 0.0, 0
    t0 = time.time()
    for f in range(max_frames):
        sim.set_pull_speed(direction * speed)
        force = sim.frame(substeps)
        strain = float(sim.disp.numpy()[0]) / gauge
        eps, Fs, Fc = probe.measure(sim)
        nb = int(sim.broken.numpy().sum())
        for k, v in (("strain", strain), ("force", force), ("direction", direction), ("slab_eps", eps),
                     ("slab_F", Fs), ("cut_F", Fc), ("n_broken", nb)):
            rec[k].append(v)
        if verbose and f % 50 == 0:
            print(f"  frame {f:5d} strain {strain:7.4f} force {force:9.1f} cut {np.round(Fc, 1)}", flush=True)
        if ti < len(targets):
            tgt = targets[ti] * mbl
            if direction > 0 and force >= tgt:
                direction, ti = -1, ti + 1
            elif direction < 0 and (force <= tgt or strain <= 0.0):
                direction, ti = 1, ti + 1
        else:
            peak = max(peak, force)
            below = below + 1 if (nb > 0 and force < 0.5 * peak) else 0
            if below >= 5 or strain > max_strain:
                break
    out = {k: np.array(v) for k, v in rec.items()}
    out.update(gauge=gauge, slab_len=probe.slab_len, zb=probe.zb, mbl=mbl, targets=np.array(targets),
               elapsed=time.time() - t0, seed=seed)
    return out


def random_targets(rng, hi_range):
    n = int(rng.integers(1, 5))
    lo_h, hi_h = np.log(hi_range[0]), np.log(hi_range[1])
    his = np.sort(np.exp(rng.uniform(lo_h, hi_h, n)))
    if rng.random() < 0.3:            # sometimes repeat the last level (bedded cycles)
        his = np.append(his, his[-1])
    t = []
    for h in his:
        t += [float(h), float(h * rng.uniform(0.02, 0.6))]
    return t


def validate():
    builder, d, mbl, _ = PRODUCTS["rope3"]
    res = run_protocol(builder(LENGTH), mbl, [0.3, 0.05], seed=0, slab_len=4 * d, verbose=True)
    F, cut = res["force"], res["cut_F"]
    ok = F > 0.05 * F.max()
    rel = (cut[ok] - F[ok, None]) / F[ok, None]
    print(f"slabs {len(res['zb']) - 1} x {res['slab_len'] * 1e3:.1f} mm, frames {len(F)}, {res['elapsed']:.0f} s")
    print(f"cut force / clamp force - 1 per plane: mean {np.round(rel.mean(0), 3)}  std {np.round(rel.std(0), 3)}")
    e, s = res["slab_eps"], res["strain"]
    print(f"slab strain vs clamp strain (frames with F > 5 %): mean diff {np.round((e[ok] - s[ok, None]).mean(0), 4)}")
    i = int(np.argmax(F))
    print(f"at peak {F[i]:.0f} N: slab strains {np.round(e[i], 4)}, clamp strain {s[i]:.4f}")


def gen(keys):
    OUT.mkdir(parents=True, exist_ok=True)
    runs = int(os.environ.get("PILOT_RUNS", 6))
    for key in keys:
        builder, d, mbl, hi_range = PRODUCTS[key]
        for r in range(runs):
            path = OUT / f"{key}_{r:02d}.npz"
            if path.exists():
                continue
            rng = np.random.default_rng(1000 + r)
            targets = [] if r == 0 else random_targets(rng, hi_range)
            res = run_protocol(builder(LENGTH), mbl, targets, seed=r, slab_len=4 * d)
            np.savez_compressed(path, product=key, diameter=d, **res)
            nb = res["n_broken"]
            print(f"{key} run {r}: targets {np.round(targets, 3).tolist()}  frames {len(res['force'])}  "
                  f"peak {res['force'].max():.0f} N  first break frame {int(np.argmax(nb > 0)) if nb.any() else -1}  "
                  f"{res['elapsed']:.0f} s", flush=True)


def main():
    wp.config.quiet = True
    wp.init()
    what = sys.argv[1] if len(sys.argv) > 1 else "validate"
    if what == "validate":
        validate()
    else:
        gen(sys.argv[2:] or list(PRODUCTS))


if __name__ == "__main__":
    main()
