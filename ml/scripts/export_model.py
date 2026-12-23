"""Export the trained rope material networks (scripts/train.py, one per rope) for the browser.

Writes public/model/index.json (per rope: scales, input layout, layer offsets, test rows) and
public/model/weights.bin (float32, little endian, all ropes back to back). The browser builds
the inputs exactly as train.load does:

  x = (eps / eps_ref, kd / k_ref, twd / t_ref)                kd = curvature x d, twd = twist x d
  c = see CONTEXT_SCALE below, then the family one-hot and N_RESERVED zeros (rate)
  energy net -> g;  N / mbl = dg/dx0,  M / (mbl d) = m_scale dg/dx1,  Q / (mbl d) = q_scale dg/dx2
  util net   -> (largest fiber utilisation, mean fiber utilisation)

set_table gives the set (input `set`) from the largest strain so far, for the solver to evolve.
Test rows hold the network outputs computed here (g, dg/dx, util) for a few held-out rows, so
the browser inference can be checked against PyTorch.

  uv run python scripts/export_model.py [run_dir]     (default runs/train_v14)

A run folder of a rope may hold cut_table.json: break load of a section with 0, 1/20 .. 1/2 of its
fibres cut over the intact one, used instead of the one the browser works out from the networks.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "public" / "model"
# context columns in train.load order: (name, divisor), divisor "ref" / "k_ref" / "t_ref" or a
# number (pin_curv is d / pin diameter, qn the contact line load x d / mbl times 10)
CONTEXT_SCALE = [("eps_lay", "ref"), ("kd_lay", "k_ref"), ("twd_lay", "t_ref"), ("eps_max", "ref"), ("eps_rev", "ref"),
                 ("dir", 1.0), ("kd_max", "k_ref"), ("pin_curv", 1.0), ("qn", 0.1), ("cut", 1.0), ("brk", 1.0),
                 ("near2", 1.0), ("near8", 1.0), ("near32", 1.0), ("set", "ref")]
assert [n for n, _ in CONTEXT_SCALE][:len(train.CONTEXT)] == [n for n in train.CONTEXT]


# straight pulls read for the set table, where more than the plain "ax" ones count
SET_CASES = {"rope3": ("ax", "axhi", "axst"), "elastic": ("ax", "axlk")}


def set_table(key, step=0.05, top=1.3):
    """Set / ref against the largest strain so far / ref, pure tension, intact rows: the median
    per bin, made monotone. The set does not recover on unloading in the data (the unloading
    medians match the loading ones within the p10-p90 band), so the solver reads it from eps_max.
    Bins without data continue the last slope. The near-break and strain-spread cycles count for
    nylon only, the cycles to 175 % for the shock cord (SET_CASES): the tables of polyester and
    steel stay as published (v13)."""
    z = np.load(train.FEAT / f"{key}.npz")
    metas = json.loads(str(z["meta"]))
    ref = float(z["eps_ref"])
    sc = np.array([m["scenario"] for m in metas])[z["case"]]
    m = z["inner"] & ~z["failed"] & np.isin(sc, SET_CASES.get(key, ("ax",))) & (z["brk"] <= z["cut"] + 1e-6) & (z["near32"] < 0.01)
    em, st = z["eps_max"][m] / ref, z["set"][m] / ref
    grid = np.arange(0.0, top + 1e-9, step)
    val = np.full(len(grid), np.nan)
    val[0] = 0.0
    for i in range(1, len(grid)):
        b = np.abs(em - grid[i]) < step / 2
        if b.sum() > 20:
            val[i] = float(np.median(st[b]))
    ok = np.where(~np.isnan(val))[0]
    last = ok[-1]
    slope = (val[last] - val[ok[-2]]) / (grid[last] - grid[ok[-2]]) if len(ok) > 1 else 0.0
    val = np.interp(grid, grid[ok], val[ok])
    val[last + 1:] = val[last] + max(slope, 0.0) * (grid[last + 1:] - grid[last])
    return dict(step=step, values=np.maximum.accumulate(np.maximum(val, 0.0)).round(5).tolist())


def rope_constants(key):
    p = sorted((ROOT / "data" / "dataset").glob(f"{key}_ax_*.npz"))[0]
    z = np.load(p, allow_pickle=True)
    meta = json.loads(str(z["meta"]))
    return float(z["mbl"]), float(meta["d"])


def main(run):
    OUT.mkdir(parents=True, exist_ok=True)
    blobs, offset = [], 0
    index = {"format": 1, "activation": "silu", "families": train.FAMILIES, "n_reserved": train.N_RESERVED,
             "context": [dict(name=n, scale=s) for n, s in CONTEXT_SCALE], "ropes": {}}

    def put(a):
        nonlocal offset
        a = np.ascontiguousarray(a, dtype="<f4")
        blobs.append(a.tobytes())
        o = offset
        offset += a.size
        return o

    for rd in sorted(p for p in Path(run).iterdir() if (p / "model.pt").exists()):
        key = rd.name
        ck = torch.load(rd / "model.pt")
        rep = json.loads((rd / "report.json").read_text())[key]
        d = train.load(key)
        n_in = d["x"].shape[1] + d["c"].shape[1]
        nets = {}
        for name in ("energy", "util"):
            n_out = 1 if name == "energy" else 2
            net = train.MLP(n_in, n_out, ck["hidden"])
            net.load_state_dict(ck[name])
            net.eval()
            nets[name] = net
        layers = {name: [dict(rows=l.weight.shape[0], cols=l.weight.shape[1], W=put(l.weight.detach().numpy()),
                              b=put(l.bias.detach().numpy())) for l in net.layers] for name, net in nets.items()}
        # test rows: up to 3 held-out rows per scenario, deterministic
        rng = np.random.default_rng(0)
        rows = []
        for sc in sorted(np.unique(d["sc"])):
            idx = np.where(d["test"] & (d["sc"] == sc))[0]
            idx = idx if len(idx) else np.where(d["sc"] == sc)[0]
            rows += rng.choice(idx, min(3, len(idx)), replace=False).tolist()
        x, c = torch.as_tensor(d["x"][rows]), torch.as_tensor(d["c"][rows])
        xg = x.clone().requires_grad_(True)
        g = nets["energy"](torch.cat([xg, c], 1))[:, 0]
        (dg,) = torch.autograd.grad(g.sum(), xg)
        u = nets["util"](torch.cat([x, c], 1))
        mbl, diam = rope_constants(key)
        index["ropes"][key] = dict(
            mbl=mbl, d=diam, ref=rep["ref"], k_ref=rep["k_ref"], t_ref=rep["ref"] / rep["q_scale"],
            m_scale=rep["m_scale"], q_scale=rep["q_scale"], hidden=ck["hidden"], n_x=int(d["x"].shape[1]),
            n_in=int(n_in), energy=layers["energy"], util=layers["util"], set_table=set_table(key),
            eps_train_max=float(np.percentile(d["x"][:, 0], 99.9) * d["ref"]),
            test=[dict(x=x[i].tolist(), c=c[i].tolist(), g=float(g[i]), dg=dg[i].tolist(), util=u[i].tolist())
                  for i in range(len(rows))])
        if (rd / "cut_table.json").exists():
            index["ropes"][key]["cut_table"] = json.loads((rd / "cut_table.json").read_text())
        print(f"{key}: mbl {mbl:.0f} N, d {diam * 1e3:.1f} mm, {n_in} inputs, hidden {ck['hidden']}, {len(rows)} test rows")
    (OUT / "weights.bin").write_bytes(b"".join(blobs))
    index["n_floats"] = offset
    (OUT / "index.json").write_text(json.dumps(index))
    print(f"{OUT / 'weights.bin'}: {offset * 4 / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "runs" / "train_v14")
