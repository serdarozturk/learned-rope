"""Rope material model, first version (phase 3): one network per rope, trained on the slab
rows of scripts/features.py. One network for all four ropes fitted each of them worse than
its own network (nylon on pin 1.35 -> 1.8 % alone vs joint, moment 3 -> 12 %); the solver
evaluates one rope at a time anyway.

Energy: g(x, c) with x = (eps / eps_ref, kd / k_ref, twd / t_ref) and c the context (history,
contact, damage, rope one-hot, a reserved rate slot). The stored energy per unit length / mbl
is psi = eps_ref * g, so tension, bending moment and torque are its derivatives:
  N / mbl = dg/dx0,  M / (mbl d) = (eps_ref / k_ref) dg/dx1,  Q / (mbl d) = (eps_ref / t_ref) dg/dx2
k_ref = eps_ref / m_scale and t_ref = eps_ref / q_scale per rope put the derivatives on the
scale of their targets. Twist is not imposed in the data; it comes from the lay (on pins the
strand turns), and for a laid rope it changes the tension a lot. The
context is held fixed in the derivatives: at a given loading history the rope is elastic,
history changes are events (roadmap, decision 7). A penalty keeps the Hessian of g in x
positive (stable solver). A second network gives the fiber utilisation (largest, mean).

Branch conditions (weight TR_BRANCH, at histories sampled from real rows: maximum em, a
reversal er between the set and em, a strain e between er and em):
  - unloading starts at the force of the loading it leaves: N(em | em, em, -1) = N(em | first
    loading to em);
  - reloading starts at the force where unloading stopped: N(er | em, er, +1) = N(er | em, em, -1);
  - a loop dissipates: reloading lies on or above unloading, N(e | em, er, +1) >= N(e | em, em, -1).
The data obey them (force is continuous at a reversal, ropes have hysteresis); the network
missed them by up to ~8 % of the force at the reversal (steel unloaded from above its loading
curve), which inverted small loops and created energy in the solver (notes, open item 13).

  uv run python scripts/train.py [rope ...]   one model per rope in TR_OUT/<rope>/
  TR_EVAL=1 uv run python scripts/train.py [rope ...]   branch conditions of TR_OUT/<rope>/model.pt only
  env: TR_STEPS, TR_HIDDEN, TR_BATCH, TR_DEVICE, TR_OUT, TR_FEAT, TR_FOLD, TR_BRANCH
Straight pulls (ax, axhi, axst, axlk) are one group of rows with STRAIGHT_PARTS parts of a batch, drawn
evenly over the largest strain so far and over loading / unloading. As a scenario of its own axhi
(five cases near the break) had as many rows in a batch as all other pulls together, and nylon lost
its set at small strain (notes, "Near-break cycles").
Cases whose file number (rope3_pin_013.npz: 13) % 10 == TR_FOLD (default 9) are held out, so the
split stays put when cases of a new scenario are added (it used the running index over all files
before 2026-12-19: runs up to v12 held out other cases).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
FEAT = Path(os.environ.get("TR_FEAT", ROOT / "data" / "features"))
FOLD = int(os.environ.get("TR_FOLD", 9))     # held-out cases: file number % 10 == FOLD
FAMILIES = ["rope3", "braid", "steel", "elastic"]
CONTEXT = ["eps_lay", "kd_lay", "twd_lay", "eps_max", "eps_rev", "dir", "kd_max", "pin_curv", "qn", "cut", "brk", "near2", "near8", "near32", "set"]
STRAIGHT = ("ax", "axhi", "axst", "axlk")
STRAIGHT_PARTS = 2
N_RESERVED = 1          # rate, zero until its data exists
X_MAX = 2.0            # rows with a strain above this many eps_ref are left out
STEPS = int(os.environ.get("TR_STEPS", 6000))
HIDDEN = int(os.environ.get("TR_HIDDEN", 256))
BATCH_PER_ROPE = int(os.environ.get("TR_BATCH", 2048))
DEV = os.environ.get("TR_DEVICE", "cpu")
OUT = Path(os.environ.get("TR_OUT", ROOT / "runs" / "train_v1"))
W_BRANCH = float(os.environ.get("TR_BRANCH", 1.0))
I_LAY, I_EM, I_ER, I_DIR, I_SET = (CONTEXT.index(k) for k in ("eps_lay", "eps_max", "eps_rev", "dir", "set"))
# Working force of a rope / its break load, where that is far below 1: errors of the tension count
# relative to it. The shock cord works at 30-150 N and breaks at 1440 N; measured against the break
# load its tension hardly counted beside its bending moment. On pins the error fell from 3.1 to 1.6 N
# (notes, "Shock cord to 175 %: training"). TR_NSCALE overrides it.
N_SCALE = {"elastic": 0.1}
torch.set_num_threads(4)
torch.manual_seed(0)


def load(key):
    z = np.load(FEAT / f"{key}.npz")
    metas = json.loads(str(z["meta"]))
    ref = float(z["eps_ref"])
    # leave out the rope after failure (not quasi-static) and the strain of a slab across a
    # gap (fibers broken there, the strain is the opening of the gap)
    keep = z["inner"] & (z["brk"] <= 0.5) & ~z["failed"] & (z["eps"] <= X_MAX * ref)
    g = lambda k: z[k][keep].astype(np.float32)
    case = z["case"][keep]
    sc = np.array([m["scenario"] for m in metas])[case]
    num = np.array([int(Path(m["file"]).stem.rsplit("_", 1)[1]) for m in metas])
    # moments are trusted everywhere for steel (balance error 0.2 %), only in held bends for
    # ropes whose fibers slide (notes, "Known limit, bending moment while fibers slide")
    m_ok = np.ones(keep.sum(), bool) if key == "steel" else z["settled"][keep]
    m_scale = float(np.percentile(np.abs(g("Mb")[m_ok]), 99))
    q_scale = float(np.percentile(np.abs(g("Q")[m_ok]), 99))
    k_ref, t_ref = ref / m_scale, ref / q_scale
    pin_curv = np.where(g("pin_dd") > 0, 1.0 / np.maximum(g("pin_dd"), 1e-3), 0.0)
    ctx = np.column_stack([g("eps_lay") / ref, g("kd_lay") / k_ref, g("twd_lay") / t_ref, g("eps_max") / ref, g("eps_rev") / ref, g("dir"), g("kd_max") / k_ref, pin_curv, 10 * g("qn"),
                           g("cut"), g("brk"), g("near2"), g("near8"), g("near32"), g("set") / ref,
                           np.tile(np.eye(len(FAMILIES))[FAMILIES.index(key)], (keep.sum(), 1)),
                           np.zeros((keep.sum(), N_RESERVED))])
    return dict(key=key, ref=ref, k_ref=k_ref, m_scale=m_scale, q_scale=q_scale,
                x=np.column_stack([g("eps") / ref, g("kd") / k_ref, g("twd") / t_ref]),
                c=ctx.astype(np.float32), N=g("N"), M=g("Mb") / m_scale, Q=g("Q") / q_scale, m_ok=m_ok, U=np.column_stack([g("util_max"), g("util_mean")]),
                test=num[case] % 10 == FOLD, sc=sc, unload=g("dir") < 0, pin=g("pin_dd") > 0)


class MLP(nn.Module):
    def __init__(self, n_in, n_out, hidden, depth=3):
        super().__init__()
        dims = [n_in] + [hidden] * depth + [n_out]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, h):
        for i, lin in enumerate(self.layers):
            h = lin(h)
            if i < len(self.layers) - 1:
                h = nn.functional.silu(h)
        return h

    def export(self):
        return dict(activation="silu", layers=[dict(W=l.weight.tolist(), b=l.bias.tolist()) for l in self.layers])


def energy_grads(net, x, c, hessian=False):
    x = x.detach().requires_grad_(True)
    g = net(torch.cat([x, c], 1))[:, 0]
    (d,) = torch.autograd.grad(g.sum(), x, create_graph=True)
    if not hessian:
        return d
    H = torch.stack([torch.autograd.grad(d[:, k].sum(), x, create_graph=True)[0] for k in range(x.shape[1])], 1)
    return d, 0.5 * (H + H.transpose(1, 2))


def branch_terms(net, x, c, gen=None):
    """Branch conditions (module docstring) at histories sampled from the rows x, c: returns
    the gaps (unloading start - loading, reloading start - unloading end) and the loop excess
    relu(unloading - reloading), all in N / mbl, and the force at the maximum."""
    em = c[:, I_EM]
    keep = em > 0.05
    x, c, em = x[keep], c[keep], em[keep]
    st = torch.minimum(torch.clamp(c[:, I_SET], min=0.0), 0.95 * em)
    u1 = torch.rand(len(em), generator=gen, device=x.device)
    u2 = torch.rand(len(em), generator=gen, device=x.device)
    er = st + (em - st) * u1
    e = er + (em - er) * u2
    def force(x0, em_, er_, dr, rows=slice(None)):
        xx = x[rows].clone(); xx[:, 0] = x0
        cc = c[rows].clone()
        cc[:, I_LAY] = c[rows, I_LAY] + (x0 - x[rows, 0]); cc[:, I_EM] = em_; cc[:, I_ER] = er_; cc[:, I_DIR] = dr
        return energy_grads(net, xx, cc)[:, 0]
    one = torch.ones_like(em)
    # the unloading start only on loading rows: their last reversal is the history of the loading
    # that reached em (an unloading row does not say which loading led to its maximum; a virgin
    # loading there contradicted the data and cost fit)
    ld = c[:, I_DIR] > 0
    eml = em[ld]
    first = force(eml, eml, torch.minimum(c[ld, I_ER], eml), one[ld], ld)
    gap_top = force(eml, eml, eml, -one[ld], ld) - first
    unl_er = force(er, em, em, -one)
    gap_bot = force(er, em, er, one) - unl_er
    loop = torch.relu(force(e, em, em, -one) - force(e, em, er, one))
    return gap_top, gap_bot, loop, first


def branch_report(net, d, T):
    """Branch conditions on (up to) 20000 rows of the held-out and training cases."""
    out = {}
    gen = torch.Generator(device=DEV).manual_seed(3)
    for split, m in (("train", ~d["test"]), ("test", d["test"])):
        sel = np.where(m)[0]
        sel = sel[np.random.default_rng(2).choice(len(sel), min(len(sel), 20000), replace=False)]
        top, bot, loop, first = (t.detach().cpu().numpy() for t in branch_terms(net, T(d["x"][sel]), T(d["c"][sel]), gen))
        rel = np.abs(top) / np.maximum(first, 1e-3)
        out[split] = dict(top_rms=100 * float(np.sqrt(np.mean(top ** 2))), top_rel_p95=100 * float(np.percentile(rel, 95)),
                          top_above=100 * float(np.mean(top > 0.002)), bot_rms=100 * float(np.sqrt(np.mean(bot ** 2))),
                          loop_inverted=100 * float(np.mean(loop > 0.001)), loop_rms=100 * float(np.sqrt(np.mean(loop ** 2))), n=int(len(top)))
    return out


def print_branch(key, br):
    for split, r in br.items():
        print(f"  {key} {split:5s} branch: unloading start - loading rms {r['top_rms']:.2f} % mbl (95th pct {r['top_rel_p95']:.1f} % of the force, "
              f"{r['top_above']:.0f} % start above); reloading start - unloading rms {r['bot_rms']:.2f} % mbl; "
              f"inverted loops {r['loop_inverted']:.1f} % of samples (rms {r['loop_rms']:.2f} % mbl)  n {r['n']}", flush=True)


def main(keys):
    if os.environ.get("TR_EVAL"):
        for key in keys:
            d = load(key)
            ck = torch.load(OUT / key / "model.pt", map_location=DEV)
            net = MLP(d["x"].shape[1] + d["c"].shape[1], 1, ck["hidden"]).to(DEV)
            net.load_state_dict(ck["energy"])
            print_branch(key, branch_report(net, d, lambda a: torch.as_tensor(a, device=DEV)))
        return
    for key in keys:
        torch.manual_seed(0)
        np.random.seed(0)
        fit([key], OUT / key)


def fit(keys, out):
    data = [load(k) for k in keys]
    n_ctx = data[0]["c"].shape[1]
    w_n = 1.0 / float(os.environ.get("TR_NSCALE", N_SCALE.get(keys[0], 1.0) if len(keys) == 1 else 1.0)) ** 2
    n_x = data[0]["x"].shape[1]
    energy, util = MLP(n_x + n_ctx, 1, HIDDEN).to(DEV), MLP(n_x + n_ctx, 2, HIDDEN).to(DEV)
    opt = torch.optim.Adam(list(energy.parameters()) + list(util.parameters()), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    T = lambda a: torch.as_tensor(a, device=DEV)
    # every batch: equal parts per rope and scenario, BATCH_PER_ROPE rows per rope (a fixed total
    # batch starves each rope as ropes are added: nylon went 1.56 -> 2.00 % on pin, train rows)
    groups = []
    for di, d in enumerate(data):
        for s in np.unique(d["sc"]):
            if s not in STRAIGHT:
                groups.append((di, np.where(~d["test"] & (d["sc"] == s))[0], None))
        idx = np.where(~d["test"] & np.isin(d["sc"], STRAIGHT))[0]
        cell = 2 * np.floor(d["c"][idx, I_EM] / 0.1).astype(int).clip(0, 15) + d["unload"][idx]
        n = np.bincount(cell)
        # cells with few rows are not repeated more than ten times as often as the average row
        w = 1.0 / np.maximum(n[cell], 0.1 * len(idx) / np.count_nonzero(n))
        groups += [(di, idx, np.cumsum(w) / w.sum())] * STRAIGHT_PARTS
    per = max(1, BATCH_PER_ROPE * len(data) // len(groups))
    def draw(idx, cum):
        return np.random.choice(idx, per) if cum is None else idx[np.minimum(np.searchsorted(cum, np.random.random(per)), len(idx) - 1)]
    tens = [{k: T(d[k]) for k in ("x", "c", "N", "M", "Q", "U")} | {"m_ok": T(d["m_ok"].astype(np.float32))} for d in data]
    t0 = time.time()
    for step in range(STEPS + 1):
        parts = [(di, torch.as_tensor(draw(idx, cum), device=DEV)) for di, idx, cum in groups]
        cat = lambda k: torch.cat([tens[di][k][i] for di, i in parts])
        x, c, N, M, Q, U, mok = cat("x"), cat("c"), cat("N"), cat("M"), cat("Q"), cat("U"), cat("m_ok")
        hs = slice(0, 512)
        d, H = energy_grads(energy, x[hs], c[hs], hessian=True)
        d_all = torch.cat([d, energy_grads(energy, x[512:], c[512:])])
        loss_n = ((d_all[:, 0] - N) ** 2).mean()
        loss_m = (mok * ((d_all[:, 1] - M) ** 2 + (d_all[:, 2] - Q) ** 2)).sum() / mok.sum().clamp(min=1)
        u = util(torch.cat([x, c], 1))
        loss_u = ((u - U) ** 2).mean()
        # Hessian positive semi-definite: penalise negative eigenvalues
        loss_h = torch.relu(-torch.linalg.eigvalsh(H)).sum(1).mean()
        loss = w_n * loss_n + loss_m + loss_u + 1e-3 * loss_h
        loss_b = torch.zeros((), device=DEV)
        if W_BRANCH > 0:
            top, bot, loop, _ = branch_terms(energy, x[:512], c[:512])
            if len(top):
                loss_b = (top ** 2).mean() + (bot ** 2).mean() + (loop ** 2).mean()
                loss = loss + W_BRANCH * w_n * loss_b
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0:
            print(f"step {step:6d}  N {loss_n.item() ** 0.5:.4f}  M {loss_m.item() ** 0.5:.4f}  util {loss_u.item() ** 0.5:.4f}"
                  f"  hessian {loss_h.item():.2e}  branch {loss_b.item() ** 0.5:.4f}  {time.time() - t0:5.0f} s", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    report = {}
    with torch.no_grad():
        pass
    for d in data:
        rows = {}
        for split in ("train", "test"):
            m = d["test"] if split == "test" else ~d["test"]
            sel = np.where(m)[0]
            sel = sel[np.random.default_rng(1).choice(len(sel), min(len(sel), 200000), replace=False)]
            preds = []
            for k in range(0, len(sel), 20000):
                i = sel[k:k + 20000]
                g = energy_grads(energy, T(d["x"][i]), T(d["c"][i])).detach().cpu().numpy()
                u = util(torch.cat([T(d["x"][i]), T(d["c"][i])], 1)).detach().cpu().numpy()
                preds.append(np.column_stack([g, u]))
            p = np.concatenate(preds)
            err = lambda a, b, w=None: float(np.sqrt(np.mean((a - b) ** 2))) if w is None else float(np.sqrt(np.sum(w * (a - b) ** 2) / max(w.sum(), 1)))
            for sc in np.unique(d["sc"][sel]):
                w = d["sc"][sel] == sc
                rows[f"{split} {sc}"] = dict(
                    N=100 * err(p[w, 0], d["N"][sel][w]),
                    N_unload=100 * err(p[w, 0], d["N"][sel][w], d["unload"][sel][w]),
                    N_pin=100 * err(p[w, 0], d["N"][sel][w], d["pin"][sel][w]),
                    M=100 * err(p[w, 1], d["M"][sel][w], d["m_ok"][sel][w]),
                    Q=100 * err(p[w, 2], d["Q"][sel][w], d["m_ok"][sel][w]),
                    util_max=100 * err(p[w, 3], d["U"][sel][w, 0]), n=int(w.sum()))
        br = branch_report(energy, d, T)
        report[d["key"]] = dict(m_scale=d["m_scale"], q_scale=d["q_scale"], k_ref=d["k_ref"], ref=d["ref"], rows=rows, branch=br)
        print_branch(d["key"], br)
        print(f"== {d['key']} (rms error: N in % of mbl, M, Q in % of their scales {d['m_scale']:.4f}, {d['q_scale']:.4f}, util in % points)")
        for k, r in rows.items():
            print(f"  {k:11s} N {r['N']:5.2f}  unloading {r['N_unload']:5.2f}  on pin {r['N_pin']:5.2f}  M {r['M']:6.2f}  Q {r['Q']:6.2f}  "
                  f"util_max {r['util_max']:5.2f}  rows {r['n']}")
    torch.save(dict(energy=energy.state_dict(), util=util.state_dict(), keys=keys, context=CONTEXT, hidden=HIDDEN), out / "model.pt")
    (out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:] or FAMILIES)
