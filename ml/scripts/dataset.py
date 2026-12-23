"""Training data for the learned rope material (phase 2c): fiber-level tests recorded as
rope-level fields (rope_sim/record.py). The case list is a fixed random design: case i of a
scenario always has the same parameters, so a set can be extended without redoing it.

  uv run python scripts/dataset.py check                 # recorder checks (rods, straight, pin, work balance)
  uv run python scripts/dataset.py plan 0 4              # list cases 0..3 of every scenario and rope
  uv run python scripts/dataset.py gen 0 4 [rope ...]    # simulate them (existing files are skipped)
  uv run python scripts/dataset.py set 0 5 rope3 steel   # the real set: blocks 0..4, one block = 20 cases per
                                                         # rope in the shares of SCENARIOS
  uv run python scripts/dataset.py report                # coverage and run times of what is on disk
Env: DS_SCENARIOS=ax,pin  DS_DIR=ml/data/dataset  DS_UNTIL=22:15 (stop at this time)
     DS_START_UNTIL=21:30 (start no new case after this time; those running go on to DS_UNTIL)
     DS_PART=0/3 (only every third case, from the first: for three runs at the same time)

A case that is stopped (DS_UNTIL, or the process ends) continues from its last state when `gen` / `set` is
run again: <case>.state.npz next to the results, saved every 5 minutes and at the stop.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import warp as wp

from rope_sim.geometry import RopeSpec
from rope_sim.materials import STEEL
from rope_sim.pins import PinPath, path_length, run_pins
from rope_sim.products import PRODUCTS
from rope_sim.protocol import Case, Stopped, run_case
from rope_sim.record import slab_strains
from rope_sim.tensile import run_tensile

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("DS_DIR", ROOT / "data" / "dataset"))
# d: rope diameter (m); lay: lay length the pin spacing is measured in and that sets the leg
# length (shock cord: sheath braid pitch); mbl: straight break load of the simulated rope (N);
# dd: range of pin diameter / rope diameter
ROPES = {
    "rope3": dict(d=6e-3, lay=4.4 * 6e-3, mbl=8900.0, dd=(1.0, 12.0)),
    "braid": dict(d=8e-3, lay=0.030, mbl=9000.0, dd=(1.0, 12.0)),
    "steel": dict(d=5e-3, lay=14.0 * 5e-3, mbl=23100.0, dd=(2.0, 25.0)),
    "elastic": dict(d=8e-3, lay=0.008, mbl=1440.0, dd=(1.0, 12.0)),
}
# The shock cord ends here: past ~150 % its sheath locks from the ends inwards and the force is no
# longer the same along the rope (range 13-37 % of the load at 165 %, under 2 % at 140 %)
CORD_STRAIN = 1.4
STRAIGHT = 0.20       # specimen length (m); 0.13 m between the protected ends
# scenario -> cases in one block of the set
# (axhi, added last so the seeds of the others stay: straight cycles that unload from 60-95 % of
# the break load, where a drop catch goes; the targets below stop at 75 %)
# (axst: nylon only, 40 cases spread evenly over the STRAIN the unloading starts from, 2-30 %; not
# part of the blocks: DS_SCENARIOS=axst dataset.py gen 0 40 rope3)
# (axlk: shock cord only, 12 cases of cycles up to 175 % strain, into the sheath lock: DS_SCENARIOS=axlk
# dataset.py gen 0 12 elastic. Any first few of them cover the strains evenly)
SCENARIOS = {"ax": 4, "cut": 3, "pin": 5, "slide": 3, "two": 3, "free": 2, "axhi": 1, "axst": 0, "axlk": 0}
CORD_LOCK = 1.75      # converged at 4 iterations up to here (notes, "Shock cord past sheath lock")
# first loading of the simulated nylon rope (rope3_ax_000), strain -> load / mbl
NYLON_VIRGIN = ((0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30),
                (0, 0.028, 0.067, 0.107, 0.151, 0.198, 0.248, 0.304, 0.366, 0.434, 0.509, 0.592, 0.677, 0.777, 0.884, 0.951))


def targets(rng, key):
    """Upper and lower levels of the load cycles: upper levels spread over the whole range on a
    log scale, in any order, every reversal depth including slack."""
    hi = (0.05, 1.3) if key == "elastic" else (0.02, 0.75)
    n = int(rng.integers(1, 5))
    out = []
    for h in np.exp(rng.uniform(np.log(hi[0]), np.log(hi[1]), n)):
        out += [float(h), float(h * rng.choice([0.0, rng.uniform(0.0, 0.8)], p=[0.25, 0.75]))]
    return out


def targets_high(rng, key):
    """Cycles near the break: one to three upper levels at 60-95 % of the break load (shock cord:
    of its strain limit), rising, each unloaded to slack or part way."""
    hi = (0.9, 1.35) if key == "elastic" else (0.6, 0.95)
    out = []
    for h in np.sort(rng.uniform(hi[0], hi[1], int(rng.integers(1, 4)))):
        out += [float(h), float(h * rng.choice([0.0, rng.uniform(0.0, 0.6)], p=[0.5, 0.5]))]
    return out


def targets_strata(rng, i):
    """Nylon cycles whose unloading strains fill 2-24 % (cases 0-24) and 24-29.5 % (25-39) evenly,
    and the largest strain. Cases 0-24: two rising peaks 11 points apart; 25-39: every other case
    starts with a peak at 8-22 %. After the last peak the rope is loaded to it again (0.6-1.0 of
    the load) and unloaded, as a weight dropped again does. Two in three unloadings go to slack."""
    if i < 25:
        first = 0.02 + 0.11 * (7 * i % 25 + rng.random()) / 25
        peaks = [first, first + 0.11]
    else:
        k = i - 25
        peaks = [0.24 + 0.055 * (4 * k % 15 + rng.random()) / 15]
        if k % 2:
            peaks.insert(0, float(rng.uniform(0.08, 0.22)))
    out = []
    down = lambda h: float(h * rng.choice([0.0, rng.uniform(0.0, 0.6)], p=[2 / 3, 1 / 3]))
    for e in peaks:
        h = float(np.interp(e, *NYLON_VIRGIN))
        out += [h, down(h)]
    h *= float(rng.uniform(0.6, 1.0))
    return out + [h, down(h)], float(peaks[-1])


def targets_lock(rng, i):
    """Shock cord cycles and the strain the last loading ends at. The first peaks fill 115-175 % evenly.
    Even cases load to 0.7-1.0 of the peak again and unload, as the bounces of a jump do; odd ones
    are pulled on to 175 %, past the peak. Half of the unloadings go to slack."""
    top = 1.15 + (CORD_LOCK - 1.15) * ((5 * i + 11) % 12 + rng.random()) / 12
    down = lambda h: float(h * rng.choice([0.0, rng.uniform(0.1, 0.6)]))
    out = [float(top), down(top)]
    if i % 2:
        return out, CORD_LOCK
    again = float(top * rng.uniform(0.7, 1.0))
    return out + [again, down(again)], 1e-6      # ends with the unloading


def free_path(arc, angles, d):
    """Path whose arcs have the total length `arc` and the given angles. PinPath wants a pin
    radius; its arc radius is that plus half the rope and a 2 % clearance."""
    return PinPath(arc / sum(abs(a) for a in angles) - 0.5 * d - 0.02 * d, angles, (0.0,) * (len(angles) - 1))


def make_case(key, scenario, i):
    rng = np.random.default_rng([i, list(ROPES).index(key), list(SCENARIOS).index(scenario)])
    r = ROPES[key]
    d = r["d"]
    kw = dict(spacing=d, mbl=r["mbl"], seed=i, by_strain=key == "elastic",
              stop_strain=CORD_STRAIN if key == "elastic" else None)
    n_fibers = len(PRODUCTS[key][0](0.05).fibers)

    def cuts(p_none):
        if rng.random() < p_none:
            return []
        n = int(rng.integers(1, max(2, int(0.4 * n_fibers)) + 1))
        near = rng.uniform(0.35, 0.65)      # all cuts at one place, or spread
        at = [near] * n if rng.random() < 0.5 else list(rng.uniform(0.3, 0.7, n))
        return [(int(f), float(z)) for f, z in zip(rng.choice(n_fibers, n, replace=False), at)]

    if scenario in ("ax", "cut"):
        # case 0 of each is a plain pull to failure
        t = [] if i == 0 else targets(rng, key)
        return Case(STRAIGHT, targets=t, cuts=cuts(0.0) if scenario == "cut" else [], **kw)
    if scenario == "axhi":
        return Case(STRAIGHT, targets=targets_high(rng, key), **kw)
    if scenario == "axst":
        assert key == "rope3"
        t, top = targets_strata(rng, i)
        # no pull to failure: the last loading ends just past the largest strain so far
        return Case(STRAIGHT, targets=t, **dict(kw, stop_strain=top + 0.01))
    if scenario == "axlk":
        assert key == "elastic"
        t, end = targets_lock(rng, i)
        return Case(STRAIGHT, targets=t, records=300, **dict(kw, stop_strain=end))
    if scenario == "free":
        # the whole rope between the clamps bends, over three lay lengths or more (clamped
        # ends stop the fibers from sliding; over whole lays the length differences cancel)
        L = 0.01 + max(3.0 * r["lay"], 12.0 * d)
        arc = L - 0.008
        s_shape = rng.random() < 0.4
        a = float(np.exp(rng.uniform(np.log(0.3), np.log(3.5)))) * (2.0 if s_shape else 1.0)
        path = free_path(arc, (a / 2, -a / 2) if s_shape else (a,), d)
        bends = [1.0, 0.0] if i == 0 else [float(v) for v in rng.uniform(0.2, 1.0, 2)] + [0.0, 1.0]
        pre = 0.05 * rng.uniform(0.1, 1.0) if key == "elastic" else 10 ** rng.uniform(-3.0, -1.3)
        return Case(L, path=path, pins=False, bends=bends, preload=float(pre), **kw)
    dd = float(np.exp(rng.uniform(np.log(r["dd"][0]), np.log(r["dd"][1]))))
    if scenario == "two":
        dd = min(dd, 6.0)
        angles = (float(rng.uniform(0.5, np.pi / 2)), float(rng.uniform(0.5, np.pi / 2) * rng.choice([-1, 1])))
        gaps = (float(r["lay"] * rng.uniform(0.1, 1.5)),)
    else:
        angles, gaps = (float(rng.uniform(np.pi / 6, np.pi)),), ()
    path = PinPath(0.5 * dd * d, angles, gaps)
    return Case(path_length(path, d, max(r["lay"], 0.5 * 0.04)), path=path, mu_pin=float(rng.uniform(0.1, 0.3)),
                pull="one" if scenario == "slide" else "both", targets=[] if i == 0 else targets(rng, key),
                cuts=cuts(0.8), **kw)


def describe(c):
    p = c.path
    out = f"L {c.length:.3f}"
    if p is not None:
        out += f" D/d {2 * p.pin_radius / c.spacing:.1f} wrap " + "/".join(f"{np.degrees(a):.0f}" for a in p.angles)
        if p.gaps and c.pins:
            out += f" gap {1e3 * p.gaps[0]:.0f} mm"
    if c.bends:
        out += f" preload {c.preload:.3g} bends {np.round(c.bends, 2).tolist()}"
    if c.targets:
        out += f" targets {np.round(c.targets, 3).tolist()}"
    if c.cuts:
        out += f" cut {[f for f, _ in c.cuts]}"
    return out


def cases(lo, hi, keys, blocks=False):
    only = os.environ.get("DS_SCENARIOS")
    for b in range(lo, hi):
        for sc, share in SCENARIOS.items():
            for i in range(share * b, share * (b + 1)) if blocks else (b,):
                for key in keys:
                    if only is None or sc in only.split(","):
                        yield key, sc, i


def gen(lo, hi, keys, blocks=False):
    OUT.mkdir(parents=True, exist_ok=True)
    until = os.environ.get("DS_UNTIL")
    late = lambda t=until: bool(t) and time.strftime("%H:%M") >= t
    part, parts = (int(q) for q in os.environ.get("DS_PART", "0/1").split("/"))
    for key, sc, i in list(cases(lo, hi, keys, blocks))[part::parts]:
        path = OUT / f"{key}_{sc}_{i:03d}.npz"
        if path.exists():
            continue
        if late() or (late(os.environ.get("DS_START_UNTIL")) and not path.with_suffix(".state.npz").exists()):
            print(f"stopped at {time.strftime('%H:%M')} before {path.name}")
            return
        case = make_case(key, sc, i)
        state = path.with_suffix(".state.npz")
        try:
            res = run_case(PRODUCTS[key][0](case.length), case, checkpoint=state, stop=late)
        except Stopped as e:
            print(f"stopped at {time.strftime('%H:%M')} in {path.stem}: {e}")
            return
        p = case.path
        meta = dict(rope=key, scenario=sc, index=i, d=ROPES[key]["d"], lay=ROPES[key]["lay"], pull=case.pull,
                    pins=case.pins and p is not None, pin_radius=p.pin_radius if p else 0.0,
                    angles=list(p.angles) if p else [], gaps=list(p.gaps) if p else [], targets=case.targets,
                    bends=case.bends, preload=case.preload, cuts=case.cuts)
        tmp = path.with_suffix(".tmp.npz")   # a stopped run must not leave half a file
        np.savez_compressed(tmp, meta=json.dumps(meta), **res)
        tmp.rename(path)
        state.unlink(missing_ok=True)
        print(f"{time.strftime('%H:%M')} {path.stem:16s} {res['elapsed']:4.0f} s  {len(res['load']):4d} records x "
              f"{len(res['s'])} planes  {path.stat().st_size / 1e6:4.1f} MB  peak {res['load'].max() / case.mbl:.3f}  "
              f"broken {res['n_broken'][-1]}  {'' if res['finished'] else 'RECORD LIMIT  '}{describe(case)}", flush=True)


def work_balance(res):
    """Work of the end planes on the piece between them against the sum over the slabs of
    N d(eps) + M d(kappa) + Q d(twist). Equal for any correct set of forces, moments and
    strains, whatever the material does. The change of F from plane to plane is a load
    applied in between (inertia, damping, pins); its work is added to the ends'.
    Also returns the moment balance error dM + dc x F of each slab / largest moment."""
    q = slab_strains(res)
    mid = lambda a: 0.5 * (a[1:] + a[:-1])
    ds = q["ds"]
    parts = [np.sum(mid(q["N"]) * np.diff(q["eps"], axis=0) * ds, 1),
             np.sum(np.sum(mid(q["M"]) * np.diff(q["kappa"], axis=0), -1) * ds, 1),
             np.sum(mid(q["Q"]) * np.diff(q["twist"], axis=0) * ds, 1)]
    ext = 0.0
    c, F, M = (res[k].astype(np.float64) for k in ("c", "F", "M"))
    tan = np.gradient(c, axis=1)
    tan /= np.linalg.norm(tan, axis=2, keepdims=True)
    for j, sg in ((-1, 1.0), (0, -1.0)):
        ext = ext + sg * np.sum(mid(F[:, j]) * np.diff(c[:, j], axis=0), 1)
        ext = ext + sg * np.sum(mid(M[:, j]) * np.cross(tan[:-1, j], tan[1:, j]), 1)
    Fs = 0.5 * (F[:, 1:] + F[:, :-1])
    ext = ext + np.sum(mid(F[:, 0] - Fs[:, 0]) * np.diff(c[:, 0], axis=0), 1)
    ext = ext + np.sum(mid(Fs[:, -1] - F[:, -1]) * np.diff(c[:, -1], axis=0), 1)
    ext = ext - np.sum(mid(np.diff(Fs, axis=1)) * np.diff(c[:, 1:-1], axis=0), (1, 2))
    res_m = np.diff(M, axis=1) + np.cross(np.diff(c, axis=1), Fs)
    err = np.sqrt(np.mean(np.sum(res_m ** 2, -1))) / np.abs(M).max()
    return np.cumsum(ext), np.cumsum(np.array(parts), 1), err


def check():
    if os.environ.get("DS_CHECK") == "work":
        return check_work()
    print("1. three loose steel rods bent in an S: moment = 3 EI x curvature")
    spec = RopeSpec("rods", STEEL, 0.15)
    z = np.linspace(0, 0.15, 101)
    for a in (0, 2.0944, 4.1888):
        spec.add(np.stack([2e-3 * np.cos(a) + 0 * z, 2e-3 * np.sin(a) + 0 * z, z], -1), 0.4e-3, 0)
    spec.solver_iterations = 4
    EI = 3 * STEEL.E * np.pi * 0.4e-3 ** 4 / 4
    res = run_case(spec, Case(0.15, 5e-3, 1500.0, path=free_path(0.142, (0.7, -0.7), 5e-3), pins=False, bends=[1.0]))
    q = slab_strains(res)
    k, m = q["kappa"][-1].ravel(), q["M"][-1].ravel()
    slope = float(k @ m / (k @ k))
    print(f"   M / kappa = {slope:.4g} N m2, 3 EI = {EI:.4g} (ratio {slope / EI:.3f}), correlation "
          f"{np.corrcoef(k, m)[0, 1]:.4f}, largest curvature {np.abs(k).max():.2f} /m (arc {1.4 / 0.142:.1f})", flush=True)

    print("2. straight pull against tensile.run_tensile, same specimen and seed")
    for key in ("steel", "rope3"):
        build = PRODUCTS[key][0]
        ref = run_tensile(build(STRAIGHT), verbose=False, stop_frac=0.7)
        res = run_case(build(STRAIGHT), make_case(key, "ax", 0))
        i = int(np.argmax(res["load"]))
        q = slab_strains(res)
        half = int(np.argmax(res["load"] > 0.5 * res["load"].max()))
        sp = res["n_broken"] == 0
        N = q["N"][half] / res["load"][half]
        print(f"   {key}: peak {ref['force'].max():.0f} / {res['load'].max():.0f} N, strain at half load "
              f"{np.interp(0.5 * ref['force'].max(), ref['force'][:np.argmax(ref['force'])], ref['strain'][:np.argmax(ref['force'])]):.4f}"
              f" / {res['strain'][half]:.4f}, mean slab strain {q['eps'][half].mean():.4f}; slab load / load "
              f"{N.min():.3f}-{N.max():.3f}; util at first break {res['util'][max(0, int(sp.sum()) - 1)].max():.2f}; "
              f"{ref['elapsed']:.0f} / {res['elapsed']:.0f} s", flush=True)

    print("3. one pin 180 deg, D/d 2, steel, against pins.run_pins")
    r = ROPES["steel"]
    path = PinPath(r["d"], (np.pi,))
    L = path_length(path, r["d"], r["lay"])
    ref = run_pins(PRODUCTS["steel"][0](L), path, 0.2, verbose=False)
    res = run_case(PRODUCTS["steel"][0](L), Case(L, r["d"], r["mbl"], path=path))
    i = int(np.argmax(res["load"]))
    q = slab_strains(res)
    kd = np.linalg.norm(q["kappa"][i], axis=1) * r["d"]
    on = np.abs(q["s"] - 0.5 * L) < 0.5 * np.pi * 1.0 * r["d"]
    print(f"   peak {ref['peak']:.0f} / {res['load'].max():.0f} N; curvature x d on the pin {kd[on].mean():.3f} "
          f"(1 / (D/d + 1) x 2 = {2 / 3:.3f}), legs {kd[~on].mean():.3f}; {ref['elapsed']:.0f} / {res['elapsed']:.0f} s",
          flush=True)

    check_work()


def check_work():
    print("4. work balance, free bending and a load cycle (J)")
    for key, sc in (("rope3", "free"), ("steel", "free"), ("braid", "free"), ("rope3", "ax")):
        case = make_case(key, sc, 1)
        res = run_case(PRODUCTS[key][0](case.length), case)
        stop = int(np.argmax(res["n_broken"] > 0)) if res["n_broken"].any() else len(res["load"])
        ext, parts, err = work_balance(res)
        w = parts.sum(0)
        s = slice(0, max(stop - 1, 1))
        rng_ = np.ptp(ext[s])
        print(f"   {key} {sc} ({describe(case)}): ends {ext[s][-1]:.4g}, slabs {w[s][-1]:.4g} "
              f"(stretch {parts[0][s][-1]:.3g}, bend {parts[1][s][-1]:.3g}, twist {parts[2][s][-1]:.3g}), largest gap "
              f"{100 * np.abs(ext[s] - w[s]).max() / rng_:.1f} % of the range; moment balance error {100 * err:.1f} % of the largest moment; tension "
              f"{res['load'].min():.0f}..{res['load'].max():.0f} N; {res['elapsed']:.0f} s", flush=True)


def report():
    rows = []
    for path in sorted(OUT.glob("*.npz")):
        if path.name.endswith((".tmp.npz", ".state.npz")):
            continue
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        run = {k: z[k] for k in ("s", "c", "R", "F", "M")}
        q = slab_strains(run)
        d, mbl = meta["d"], float(z["mbl"])
        inner = (q["s"] > float(z["edge"])) & (q["s"] < float(z["length"]) - float(z["edge"]))
        ok = z["n_broken"] == 0
        k = np.linalg.norm(q["kappa"], axis=2) * d
        # straight ropes: range of the force along the rope before the first break (0 if quasi-static)
        straight = meta["scenario"] in ("ax", "cut", "axhi", "axst", "axlk") and ok.any()
        Fz = run["F"][ok][:, (run["s"] > float(z["edge"])) & (run["s"] < float(z["length"]) - float(z["edge"])), 2]
        uneven = float(np.ptp(Fz, axis=1).max() / Fz.max()) if straight else np.nan
        bad = sum(int((~np.isfinite(q[n])).sum()) for n in ("eps", "kappa", "N", "M"))
        rows.append(dict(rope=meta["rope"], sc=meta["scenario"], i=meta["index"], t=float(z["elapsed"]),
                         mb=path.stat().st_size / 1e6, n=len(z["load"]), load=float(z["load"].max()) / mbl,
                         eps=np.percentile(q["eps"][ok][:, inner], [1, 99]) if ok.any() else [np.nan] * 2,
                         k=float(np.percentile(k[:, inner], 99)), util=float(np.percentile(z["util"][ok].max((1, 2)), 99))
                         if ok.any() else np.nan, broken=int(z["n_broken"][-1]), uneven=uneven, bad=bad, fin=bool(z["finished"])))
    for r in rows:
        print(f"{r['rope']:8s}{r['sc']:6s}{r['i']:3d} {r['t']:5.0f} s {r['mb']:5.1f} MB {r['n']:5d} rec  load {r['load']:.3f}  "
              f"eps {r['eps'][0]:7.4f}..{r['eps'][1]:7.4f}  kappa d {r['k']:.3f}  util {r['util']:.2f}  broken {r['broken']:3d}"
              + (f"  uneven {100 * r['uneven']:.1f} %" if np.isfinite(r["uneven"]) else "")
              + ("" if r["fin"] else "  RECORD LIMIT") + (f"  {r['bad']} BAD VALUES" if r["bad"] else ""))
    total = sum(SCENARIOS.values())
    print("\nmean run time per rope, weighted by the scenario shares, and a full set of 100 cases per rope:")
    for key in ROPES:
        t = {s: np.mean([r["t"] for r in rows if r["rope"] == key and r["sc"] == s] or [np.nan]) for s in SCENARIOS}
        mb = np.mean([r["mb"] for r in rows if r["rope"] == key] or [np.nan])
        w = sum(SCENARIOS[s] * t[s] for s in SCENARIOS) / total
        print(f"  {key:8s} {w:5.0f} s  ->  {w * 100 / 3600:.1f} h, {mb * 0.1:.1f} GB   "
              + "  ".join(f"{s} {v:.0f}" for s, v in t.items()))


def main():
    what, args = sys.argv[1], sys.argv[2:]
    if what == "report":
        return report()
    if what == "plan":
        for key, sc, i in cases(int(args[0]), int(args[1]), args[2:] or list(ROPES)):
            print(f"{key:8s}{sc:6s}{i:3d}  {describe(make_case(key, sc, i))}")
        return
    wp.config.quiet = True
    wp.init()
    if what == "check":
        check()
    else:
        gen(int(args[0]), int(args[1]), args[2:] or list(ROPES), blocks=what == "set")


if __name__ == "__main__":
    main()
