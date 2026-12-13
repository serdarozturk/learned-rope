"""Pilot training (phase 2-pilot): one small network for all four ropes, axial behaviour only.

Input per sample (dimensionless): strain / s_p, max strain so far / s_p, strain at the last
load reversal / s_p, load direction (+1 / -1), one-hot rope family, rate slot (0 for now).
s_p is the family's strain at break. Output: rope force / reference break load.

Plain MLP (SiLU). Monotonicity in the current strain (at a fixed loading history more stretch
never gives less force, so the solver's stiffness stays positive) is trained with a penalty on
negative dF/d(strain) at the samples and at random points; a hard-constrained network
(positive weights, tanh) was tried first and fitted badly (20-50 % error after 1500 steps).

Pre-failure only: samples after the first broken fiber are dropped (damage is not learned
in the pilot). Run 5 of each family is held out as the test set.
  uv run python scripts/pilot_train.py            # train, evaluate, export
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "ml" / "data" / "pilot"
FAMILIES = ["rope3", "braid", "steel", "elastic"]
# strain scale (about the strain at break) and loss floor (fraction of break load)
STRAIN_SCALE = {"rope3": 0.30, "braid": 0.13, "steel": 0.012, "elastic": 2.4}
FLOOR = {"rope3": 0.03, "braid": 0.03, "steel": 0.03, "elastic": 0.01}
TEST_RUN = 5
HIDDEN = int(os.environ.get("PILOT_HIDDEN", 32))   # 64 fitted no better (docs/notes.md)
STEPS = int(os.environ.get("PILOT_STEPS", 20000))
torch.set_num_threads(4)


def history_features(eps, direction):
    """eps (frames,), direction (frames,): running max and strain at the last reversal."""
    emax = np.maximum.accumulate(eps)
    erev = np.zeros_like(eps)
    last = 0.0
    for i in range(len(eps)):
        if i > 0 and direction[i] != direction[i - 1]:
            last = eps[i - 1]
        erev[i] = last
    return emax, erev


def load_runs():
    runs = []
    for path in sorted(DATA.glob("*.npz")):
        z = np.load(path)
        fam = str(z["product"])
        nb = z["n_broken"]
        stop = int(np.argmax(nb > 0)) if nb.any() else len(nb)
        eps = z["slab_eps"][:stop]
        F = z["slab_F"][:stop] / float(z["mbl"])
        d = z["direction"][:stop].astype(np.float64)
        # smooth slab strains over 3 frames (probe noise) before building the history
        k = np.ones(3) / 3
        eps = np.stack([np.convolve(np.pad(e, 1, mode="edge"), k, mode="valid") for e in eps.T], 1)
        run = int(path.stem.split("_")[-1])
        runs.append(dict(fam=fam, run=run, eps=eps, mbl=float(z["mbl"]), F=F, d=d, force=z["force"][:stop] / float(z["mbl"]),
                         strain=z["strain"][:stop]))
    return runs


def build(runs):
    X, Y, W, G = [], [], [], []
    for r in runs:
        s = STRAIN_SCALE[r["fam"]]
        onehot = np.eye(len(FAMILIES))[FAMILIES.index(r["fam"])]
        for j in range(r["eps"].shape[1]):
            e = r["eps"][:, j]
            emax, erev = history_features(e, r["d"])
            n = len(e)
            x = np.column_stack([e / s, emax / s, erev / s, r["d"], np.tile(onehot, (n, 1)), np.zeros(n)])
            X.append(x)
            Y.append(r["F"][:, j])
            W.append(np.full(n, FLOOR[r["fam"]]))
            G.append(np.full(n, FAMILIES.index(r["fam"])))
    return (np.concatenate(X).astype(np.float32), np.concatenate(Y).astype(np.float32),
            np.concatenate(W).astype(np.float32), np.concatenate(G))


class Net(nn.Module):
    """y(e, c): force from the current strain e and the context c (history, family, rate)."""

    def __init__(self, n_ctx, hidden, depth=3):
        super().__init__()
        dims = [1 + n_ctx] + [hidden] * depth + [1]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, e, c):
        h = torch.cat([e[:, None], c], 1)
        for i, lin in enumerate(self.layers):
            h = lin(h)
            if i < len(self.layers) - 1:
                h = nn.functional.silu(h)
        return h[:, 0]

    def export(self):
        return dict(activation="silu", layers=[dict(W=l.weight.tolist(), b=l.bias.tolist()) for l in self.layers])


def mono_penalty(net, e, c):
    """Mean negative part of dF/de (per unit of e / s)."""
    e = e.detach().requires_grad_(True)
    y = net(e, c)
    (g,) = torch.autograd.grad(y.sum(), e, create_graph=True)
    return torch.relu(-g).mean()


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    runs = load_runs()
    train = [r for r in runs if r["run"] != TEST_RUN]
    test = [r for r in runs if r["run"] == TEST_RUN]
    X, Y, W, G = build(train)
    Xt, Yt, Wt, Gt = build(test)
    print(f"train samples {len(Y)}  test samples {len(Yt)}  ({X.nbytes / 1e6:.1f} MB)  device {dev}")
    Xg, Yg, Wg = (torch.tensor(a, device=dev) for a in (X, Y, W))
    torch.manual_seed(0)
    net = Net(X.shape[1] - 1, HIDDEN).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    gen = torch.Generator(device=dev).manual_seed(0)
    # every batch draws equally from each family (the shock cord has the most samples)
    fam_idx = [torch.tensor(np.where(G == i)[0], device=dev) for i in range(len(FAMILIES)) if (G == i).any()]
    per = 4096 // len(fam_idx)
    for step in range(STEPS):
        idx = torch.cat([fi[torch.randint(0, len(fi), (per,), device=dev, generator=gen)] for fi in fam_idx])
        x = Xg[idx]
        pred = net(x[:, 0], x[:, 1:])
        fit = (((pred - Yg[idx]) / (Wg[idx] + Yg[idx].abs())) ** 2).mean()
        # monotonicity at the samples and at random strains with the same histories
        e_rand = torch.rand(len(idx), device=dev, generator=gen) * 1.4 - 0.1
        mono = mono_penalty(net, x[:, 0], x[:, 1:]) + mono_penalty(net, e_rand, x[:, 1:])
        loss = fit + 10.0 * mono
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0 or step == STEPS - 1:
            print(f"  step {step:5d} fit {fit.item():.5f} mono {mono.item():.2e}", flush=True)

    net.eval()
    report = {}
    with torch.no_grad():
        for name, (Xs, Ys, Gs) in (("train", (X, Y, G)), ("test", (Xt, Yt, Gt))):
            xs = torch.tensor(Xs, device=dev)
            p = net(xs[:, 0], xs[:, 1:]).cpu().numpy()
            for i, fam in enumerate(FAMILIES):
                m = Gs == i
                if not m.any():
                    continue
                err = p[m] - Ys[m]
                top = np.percentile(np.abs(Ys[m]), 95)
                report[f"{name}/{fam}"] = dict(
                    rms_pct_mbl=float(100 * np.sqrt(np.mean(err ** 2))),
                    rms_pct_of_range=float(100 * np.sqrt(np.mean(err ** 2)) / max(top, 1e-9)),
                    max_force_frac=float(top), n=int(m.sum()))
    for k, v in report.items():
        print(f"  {k:14s} rms {v['rms_pct_mbl']:6.3f} % of MBL = {v['rms_pct_of_range']:5.1f} % of its force range "
              f"(95th pct {v['max_force_frac']:.3f} MBL, n {v['n']})")

    # monotonicity check: the test histories, strains swept over the whole range
    with torch.no_grad():
        xs = torch.tensor(Xt, device=dev)[::7]
        e = torch.linspace(-0.1, 1.3, 141, device=dev)
        ys = torch.stack([net(torch.full((len(xs),), float(v), device=dev), xs[:, 1:]) for v in e], 1)
        dy = torch.diff(ys, dim=1)
        viol = float((dy < -1e-4).float().mean())
        worst = float(dy.min())
    report["monotonicity"] = dict(fraction_decreasing=viol, worst_step=worst)
    print(f"  monotonicity: {100 * viol:.3f} % of grid steps decrease, worst {worst:.2e} MBL per step")

    shown = list(test)
    for fam in FAMILIES:   # families without a held-out run yet: show a training run
        if not any(r["fam"] == fam for r in test):
            shown += [dict(r, fam=fam + " (train)", fam_key=fam) for r in train if r["fam"] == fam and r["run"] == 1]
    plot(net, shown, dev)
    ref_mbl = {r["fam"]: r["mbl"] for r in runs}
    train_max = {f: float(max(r["eps"].max() for r in train if r["fam"] == f)) for f in FAMILIES}
    out = dict(families=FAMILIES, strain_scale=STRAIN_SCALE, ref_mbl=ref_mbl, train_max_strain=train_max,
               hidden=HIDDEN, inputs=[
        "eps/s", "eps_max/s", "eps_rev/s", "direction", *[f"family_{f}" for f in FAMILIES], "rate (0)"],
        output="force / reference break load", **net.export(), report=report)
    path = ROOT / "demo" / "rope" / "pilot_model.json"
    path.write_text(json.dumps(out))
    (ROOT / "ml" / "data" / "pilot_report.json").write_text(json.dumps(report, indent=1))
    print(f"wrote {path} ({path.stat().st_size / 1e3:.0f} kB)")


def plot(net, test, dev):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(test), figsize=(4.2 * len(test), 3.6))
    for ax, r in zip(np.atleast_1d(axes), test):
        key = r.get("fam_key", r["fam"])
        s = STRAIN_SCALE[key]
        onehot = np.eye(len(FAMILIES))[FAMILIES.index(key)]
        j = r["eps"].shape[1] // 2   # a middle slab
        e = r["eps"][:, j]
        emax, erev = history_features(e, r["d"])
        n = len(e)
        x = np.column_stack([e / s, emax / s, erev / s, r["d"], np.tile(onehot, (n, 1)), np.zeros(n)])
        with torch.no_grad():
            xt = torch.tensor(x, dtype=torch.float32, device=dev)
            p = net(xt[:, 0], xt[:, 1:]).cpu().numpy()
        ax.plot(100 * e, r["F"][:, j], color="0.6", lw=1.2, label="fiber sim (slab)")
        ax.plot(100 * e, p, color="C1", lw=1.0, label="learned")
        ax.set_title(r["fam"] if "fam_key" in r else f"{r['fam']} (held-out run)")
        ax.set_xlabel("slab strain %")
        ax.set_ylabel("force / break load")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "pilot_fit.png", dpi=110)


if __name__ == "__main__":
    main()
