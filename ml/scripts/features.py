"""Model inputs and targets per slab, derived from the recorded dataset (scripts/dataset.py).

  uv run python scripts/features.py build [rope ...]   # data/dataset/*.npz -> data/features/<rope>.npz
  uv run python scripts/features.py summary [rope ...] # ranges and coverage
  env: FT_OUT  output folder (default data/features)

One row per record and slab (one rope diameter long), ordered by case, record, slab, so the
neighbours of row i along the rope are rows i - 1 and i + 1 when `case`, `t` agree. All values
are dimensionless: strains / the rope's reference strain where noted, curvature x d, forces /
the straight break load (mbl), moments / (mbl d).

Inputs
  eps         axial strain (arc length, not chord); steel in bends: from the wire strain (WIRE_STRAIN)
  eps_c       the strain of the section centres, kept for checks
  kd, twd     |curvature| x d, twist x d
  eps_max     largest strain so far, eps_rev  strain at the last load reversal, dir  +1 / -1
              (reversals with a dead band of 0.5 % of the reference strain, as in the browser)
  kd_max      largest |curvature| x d so far
  on_pin      1 where the slab touches a pin, pin_dd  pin diameter / d there (0 elsewhere)
  qn          contact line load x d / mbl: the force change from plane to plane normal to the rope
  cut         fraction of fibers cut before the test, brk  fraction broken (cut included); these
              and near*, set weight each fiber by its share of the load (fiber_load_weight: the
              area share, except where a core carries far more than its area, as in polyester)
  near2, near8, near32
              broken fibers nearby: sum over fibers of weight x exp(-distance to the fiber's nearest
              break / L), L = 2, 8, 32 rope diameters. A broken fiber is slack for some distance
              from its break (friction picks its load up again), so the slab's own breaks are not
              enough; the browser knows where each fiber or sector broke and can compute the same.
  eps_lay, kd_lay, twd_lay
              the same strains averaged over one lay length centred on the slab. A wire or strand
              changes side every half lay, and on a pin their tensions even out over about a lay;
              for steel (lay 14 d) the slab's own strain does not set its tension
  set         weighted mean rest strain of the fibers (plastic set and hysteresis slider)
Targets
  N           tension / mbl
  Q           torque / (mbl d) (conjugate to twd; twist is not imposed, it comes from the lay)
  Mb          bending moment along the curvature direction / (mbl d); trust it in settled records
              only (`settled`), see notes "Known limit, bending moment while fibers slide"
  util_max    largest fiber utilisation (load / mean strength), util_mean  area-weighted mean
Flags
  inner       slab outside the protected ends, settled  record of a held bend, stage code
  failed      record after the rope failed: fibers broken and the load under 70 % of its peak so far
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rope_sim.products import PRODUCTS  # noqa: E402
from rope_sim.record import slab_strains, wire_strain  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "dataset"
OUT = Path(os.environ.get("FT_OUT", ROOT / "data" / "features"))
# reference strain per rope: about the strain at the straight break (shock cord: the data limit)
EPS_REF = {"rope3": 0.24, "braid": 0.13, "steel": 0.016, "elastic": 1.4}
# ropes whose strain input in bends comes from the mean fiber strain x this factor (fit on
# straight slabs, 2026-12-17: rope strain = 1.115 x mean wire strain, rms 5e-4, twist adds
# nothing). On a pin a 1x7 strand flattens (D/d < 8: centre 0.1 d deep, at the 90th percentile
# 0.25 d) and the centre line, and with it the centre strain, drops by up to 0.8 of the reference
# strain while the wires keep their load. In straight parts the centre strain is the consistent
# one (N / strain 2.03-2.06 in the legs of all pin cases): a wire that slipped over the pin stays
# slack along the whole leg and pulls the wire mean down (N / strain 1.74-2.71). So the input
# goes from the centre strain at kd <= WIRE_KD[0] to the wire strain at kd >= WIRE_KD[1].
# Fiber ropes keep the centre strain: their working strain is 10-100 times the flattening
# effect, and constructional stretch makes the fiber strain a poor proxy (rms 0.045).
WIRE_STRAIN = {"steel": 1.115}
WIRE_KD = (0.01, 0.04)
STAGES = ["bend", "hold", "up", "down", "pull"]
# Ropes whose records stop at the first fiber break. Shock cord break is not modelled yet, and
# the one break in its set (slide 2) is a numerical release: the core, held at strain 1.0 on the
# pin while the legs unload to 0.05, jumps to strain 6 in one record at 3 % of the break load.
STOP_AT_BREAK = ("elastic",)
# Scenarios whose slabs all get the mean strain and tension of the free length. Above ~165 %
# strain the sheath of the shock cord locks from the ends inwards, and the tension of the sections
# spreads (137 N near the ends, 95 N in the middle at 174 %), though a straight rope at rest has
# one tension. The mean hardly depends on the pull speed, the spread does (notes, "Shock cord to
# 175 %").
MEAN_ALONG = ("axlk",)
TIMED = ("stage", "u", "lam", "load", "strain", "n_broken", "dissip", "X", "c", "R", "F", "M", "T", "util",
         "broken", "set")
COLUMNS = ["eps", "eps_c", "kd", "twd", "eps_lay", "kd_lay", "twd_lay", "eps_max", "eps_rev", "dir", "kd_max", "on_pin", "pin_dd", "qn", "cut", "brk", "near2",
           "near8", "near32", "set", "N", "Mb", "Q", "util_max", "util_mean"]


def fiber_area(key, length):
    spec = PRODUCTS[key][0](length)
    a = np.array([np.pi * r ** 2 * s for r, s in zip(spec.radii, spec.area_scale)])
    return a / a.sum()


# Share of the tension the core (strand 0) carries in intact tension, for ropes where it is far
# from its area share. Polyester: the core is nearly straight, the sheath a 30 mm helix, so the
# core carries 0.76-0.78 of the load (fiber forces E * area * strain at 40 % of the break load,
# and utilisation * area: 0.75-0.82) on 0.38 of the area. With area weights a cut sheath (cut 6,
# 31 % of the area, 10.4 kN) and a cut core (cut 10, 37 %, 4.7 kN) looked alike to the model.
# Nylon and steel: load shares equal the area shares within 1 %. Shock cord: the sheath is slack
# until lockout, so its share depends on the strain; left by area.
CORE_LOAD_SHARE = {"braid": 0.77}


def fiber_load_weight(key, length, strand):
    """Weight per fiber for the damage columns (cut, brk, near*, set): its share of the load."""
    w = fiber_area(key, length)
    if key not in CORE_LOAD_SHARE:
        return w
    core = np.asarray(strand) == 0
    out = np.where(core, w / w[core].sum() * CORE_LOAD_SHARE[key], w / w[~core].sum() * (1 - CORE_LOAD_SHARE[key]))
    return out / out.sum()


def _box(a, n):
    """Mean over n neighbouring slabs centred on each slab (fewer at the ends), axis 1."""
    c = np.concatenate([np.zeros((a.shape[0], 1)), np.cumsum(a, axis=1)], 1)
    J = a.shape[1]
    lo = np.clip(np.arange(J) - n // 2, 0, J)
    hi = np.clip(np.arange(J) + (n - n // 2), 0, J)
    return (c[:, hi] - c[:, lo]) / (hi - lo)


def history(eps, band):
    """Running max, strain at the last reversal and load direction, per slab (columns)."""
    T, J = eps.shape
    emax, erev, dirn = np.empty((T, J)), np.empty((T, J)), np.empty((T, J))
    d = np.ones(J)
    ext = eps[0].copy()      # extreme since the last reversal
    rev = np.zeros(J)
    m = eps[0].copy()
    for t in range(T):
        e = eps[t]
        m = np.maximum(m, e)
        up = d > 0
        ext = np.where(up, np.maximum(ext, e), np.minimum(ext, e))
        flip = np.where(up, e < ext - band, e > ext + band)
        rev = np.where(flip, ext, rev)
        d = np.where(flip, -d, d)
        ext = np.where(flip, e, ext)
        emax[t], erev[t], dirn[t] = m, rev, d
    return emax, erev, dirn


def case_features(path):
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    key, d, mbl = meta["rope"], meta["d"], float(z["mbl"])
    z = {k: z[k] for k in z.files}
    new = (z["broken"] > z["broken"][:1]).reshape(len(z["broken"]), -1).any(1)   # cuts are broken from the start
    if key in STOP_AT_BREAK and new.any():
        z.update({k: z[k][:int(np.argmax(new))] for k in TIMED})
    ref = EPS_REF[key]
    run = {k: z[k] for k in ("s", "c", "R", "F", "M")}
    q = slab_strains(run)
    eps_c = q["eps"]
    if key in WIRE_STRAIN:
        # fibers never broken anywhere, as in the section fit (record.SectionRecorder)
        bk = z["broken"]
        whole = bk.max((0, 1)) == 0
        use = np.broadcast_to(whole, bk.shape) if whole.sum() >= 3 else bk == 0
        w = np.clip((np.linalg.norm(q["kappa"], axis=2) * d - WIRE_KD[0]) / (WIRE_KD[1] - WIRE_KD[0]), 0.0, 1.0)
        q["eps"] = eps_c + w * (WIRE_STRAIN[key] * wire_strain(z["c"], z["X"], use) - eps_c)
    T, J = q["eps"].shape
    inner = (q["s"] > float(z["edge"])) & (q["s"] < float(z["length"]) - float(z["edge"]))
    if meta["scenario"] in MEAN_ALONG:
        for k in ("eps", "N"):
            q[k] = np.repeat(q[k][:, inner].mean(1, keepdims=True), J, axis=1)
    kap = q["kappa"]
    kn = np.linalg.norm(kap, axis=2)
    kd = kn * d
    unit = np.where(kn[..., None] > 1e-9, kap / np.maximum(kn[..., None], 1e-12), 0.0)
    Mb = np.sum(q["M"] * unit, -1) / (mbl * d)
    emax, erev, dirn = history(q["eps"], 0.005 * ref)
    kd_max = np.maximum.accumulate(kd, axis=0)

    c = z["c"].astype(np.float64)
    mid = 0.5 * (c[:, 1:] + c[:, :-1])
    on_pin, pin_dd = np.zeros((T, J)), np.zeros((T, J))
    if meta["pins"]:
        Rc = meta["pin_radius"] + 0.5 * d + 0.02 * d
        for pc in np.asarray(z["centres"]):
            gap = np.hypot(mid[..., 1] - pc[1], mid[..., 2] - pc[2]) - Rc
            hit = gap < 0.3 * d
            on_pin = np.maximum(on_pin, hit)
        pin_dd = on_pin * 2.0 * meta["pin_radius"] / d
    F = z["F"].astype(np.float64)
    tan = np.diff(c, axis=1)
    tan /= np.linalg.norm(tan, axis=2, keepdims=True)
    dF = np.diff(F, axis=1)
    dFn = dF - np.sum(dF * tan, -1, keepdims=True) * tan
    qn = np.linalg.norm(dFn, axis=2) / q["ds"][None, :] * d / mbl

    w_area = fiber_area(key, float(z["length"]))
    w = fiber_load_weight(key, float(z["length"]), z["strand"])
    brk = z["broken"].astype(np.float64) @ w
    cut = np.broadcast_to(brk[:1], brk.shape)
    near = {}
    sd = q["s"] / d
    dist = np.abs(sd[:, None] - sd[None, :])                       # (J, J) in diameters
    bk = z["broken"].astype(bool)                                  # (T, J, nf)
    for L in (2, 8, 32):
        kern = np.exp(-dist / L)
        # per fiber: largest kernel value over its broken slabs = exp(-nearest distance / L)
        near[f"near{L}"] = np.einsum("tjf,f->tj", np.max(bk[:, None, :, :] * kern[None, :, :, None], axis=2), w)
    util = z["util"].astype(np.float64)
    st = z["set"].astype(np.float64) @ w
    stage = np.array([STAGES.index(s) for s in z["stage"]])
    load = z["load"].astype(np.float64)
    failed = (z["n_broken"] > 0) & (load < 0.7 * np.maximum.accumulate(load))
    failed = np.maximum.accumulate(failed)

    win = max(1, int(round(meta["lay"] / d)))
    box = lambda a: _box(a, win)
    cols = dict(eps_lay=box(q["eps"]), kd_lay=box(kd), twd_lay=box(q["twist"] * d), eps=q["eps"], eps_c=eps_c, kd=kd, twd=q["twist"] * d, eps_max=emax, eps_rev=erev, dir=dirn, kd_max=kd_max,
                on_pin=on_pin, pin_dd=pin_dd, qn=qn, cut=cut, brk=brk, set=st, N=q["N"] / mbl, Mb=Mb, Q=q["Q"] / (mbl * d),
                **near,
                util_max=util.max(2), util_mean=util @ w_area)
    out = {k: np.asarray(v, dtype=np.float32).reshape(-1) for k, v in cols.items()}
    out["t"] = np.repeat(np.arange(T), J).astype(np.int32)
    out["j"] = np.tile(np.arange(J), T).astype(np.int16)
    out["stage"] = np.repeat(stage, J).astype(np.int8)
    out["inner"] = np.tile(inner, T)
    out["settled"] = out["stage"] == STAGES.index("hold")
    out["failed"] = np.repeat(failed, J)
    return out, meta


def build(keys):
    OUT.mkdir(parents=True, exist_ok=True)
    for key in keys:
        parts, metas = [], []
        for p in sorted(p for p in SRC.glob(f"{key}_*.npz") if p.name.count(".") == 1):
            if p.name.endswith(".tmp.npz"):
                continue
            f, m = case_features(p)
            f["case"] = np.full(len(f["t"]), len(metas), dtype=np.int32)
            parts.append(f)
            metas.append(dict(m, file=p.name))
        if not parts:
            continue
        data = {k: np.concatenate([f[k] for f in parts]) for k in parts[0]}
        np.savez_compressed(OUT / f"{key}.npz", meta=json.dumps(metas), eps_ref=EPS_REF[key], **data)
        print(f"{key}: {len(metas)} cases, {len(data['t'])} rows, {(OUT / f'{key}.npz').stat().st_size / 1e6:.0f} MB",
              flush=True)


def summary(keys):
    for key in keys:
        p = OUT / f"{key}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        metas = json.loads(str(z["meta"]))
        sc = np.array([m["scenario"] for m in metas])[z["case"]]
        ok = z["inner"]
        print(f"== {key}: {len(metas)} cases, {ok.sum()} inner rows, eps_ref {float(z['eps_ref'])}")
        for name in COLUMNS:
            v = z[name][ok]
            print(f"  {name:9s} 1/50/99/max  {np.percentile(v, 1):9.4f} {np.percentile(v, 50):9.4f} "
                  f"{np.percentile(v, 99):9.4f} {v.max():9.4f}")
        for s in np.unique(sc):
            m = ok & (sc == s)
            print(f"  {s:5s} rows {m.sum():7d}  on pin {z['on_pin'][m].mean() * 100:4.1f} %  settled "
                  f"{z['settled'][m].mean() * 100:4.1f} %  broken > 0 {(z['brk'][m] > z['cut'][m]).mean() * 100:4.1f} %  "
                  f"unloading {(z['dir'][m] < 0).mean() * 100:4.1f} %")


if __name__ == "__main__":
    what, keys = sys.argv[1], sys.argv[2:] or list(EPS_REF)
    {"build": build, "summary": summary}[what](keys)
