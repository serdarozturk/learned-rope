"""Which form of rate dependence makes a slow-pull curve predict PMI's drops (tools/pmi_drops.py)?

Two-constant forms, fitted to peak force and largest stretch together, and judged on the rope left
out of the fit (five ropes). S is the slow curve of rope and knots, r the strain rate of the whole
(1/s), W the curve's top load.

  python tools/pmi_rate_forms.py      # needs numpy (ml/.venv)
"""
import numpy as np

from pmi_drops import DROPS, FT, G, LB, Rope

DT, T_END, NX = 2e-4, 1.2, 4000
ropes = [Rope(d[0], d[1], d[3] * FT) for d in DROPS]
n = len(DROPS)
name = np.array([d[0] for d in DROPS])
peak = np.array([d[5] * LB for d in DROPS])
stretch = np.array([d[6] / 100 if d[6] else np.nan for d in DROPS])
fall = np.array([d[2] * FT for d in DROPS])
L = np.array([r.length for r in ropes])
rest = np.array([r.rest for r in ropes])
m = np.array([r.w / G for r in ropes])
W = np.array([r.fmax for r in ropes])
XM = 0.8 * L
table = np.array([[r.force(x) for x in np.linspace(0, xm, NX)] for r, xm in zip(ropes, XM)])
idx = np.arange(n)


def slow(x):
    u = np.clip(x / XM, 0, 0.9999) * (NX - 1)
    i = u.astype(int)
    f = u - i
    return table[idx, i] * (1 - f) + table[idx, i + 1] * f


# force and the state q after a step: (S, dS, rate, q, a, b)
def none(S, dS, r, q, a, b): return S, q
def log_now(S, dS, r, q, a, b): return S * (1 + a * np.log10(np.maximum(r, 1e-3) / 1e-3)), q
def power(S, dS, r, q, a, b): return S * (1 + a * np.maximum(r, 0) ** b), q
def viscous(S, dS, r, q, a, b): return S + a * W * np.maximum(r, 0) ** b, q
def relax_mult(S, dS, r, q, a, b):
    q = (q + a * dS) / (1 + DT / b)
    return S + q, q
def relax_add(S, dS, r, q, a, b):
    q = (q + a * W * r * DT) / (1 + DT / b)
    return S + q, q
def friction(S, dS, r, q, a, b):          # builds up over 1 % strain to a share a of W, plus b of S
    q = np.minimum(q + a * W * r * DT / 0.01, a * W)
    return S * (1 + b) + q, q


g = np.geomspace
FORMS = {
    "slow curve": (none, [0], [0]),
    "S (1 + a log10 r)": (log_now, np.linspace(0, 0.4, 21), [0]),
    "S (1 + a r^b)": (power, g(0.02, 1.5, 16), [0.1, 0.2, 0.35, 0.5, 0.75, 1.0]),
    "S + a W r^b": (viscous, g(0.004, 0.2, 14), [0.1, 0.2, 0.35, 0.5, 0.75, 1.0]),
    "S + relaxing a dS, time b": (relax_mult, g(0.1, 4, 12), g(0.01, 1, 10)),
    "S + relaxing a W de, time b": (relax_add, g(0.1, 6, 12), g(0.01, 1, 10)),
    "S (1 + b) + friction a W": (friction, np.linspace(0, 0.12, 13), [0, 0.05, 0.1, 0.15, 0.2, 0.3]),
}


def run(form, a, b):
    """peak and stretch over measured, all drops"""
    x, v, q = np.zeros(n), np.sqrt(2 * G * np.maximum(fall - rest, 0)), np.zeros(n)
    S, top, going = slow(x), np.zeros(n), np.ones(n, bool)
    for _ in range(int(T_END / DT)):
        S1 = slow(x)
        F, q = form(S1, S1 - S, v / L, q, a, b)
        S = S1
        top = np.where(going, np.maximum(top, F), top)
        v = np.where(going, v + (G - F / m) * DT, 0.0)
        going &= v > 0
        x = x + np.where(going, v, 0) * DT
        if not going.any():
            break
    return top / peak, (x - rest) / L / stretch


def cost(p, s, k):
    return np.nanmean(np.log(p[k]) ** 2) + np.nanmean(np.log(s[k]) ** 2)


print(f"{'':30s} best a, b     | fitted on all: peak, stretch (rms %) | on the rope left out: peak, stretch (rms %)")
for label, (form, A, B) in FORMS.items():
    res = [(a, b, *run(form, a, b)) for a in A for b in B]
    al = np.ones(n, bool)
    best = min(res, key=lambda q: cost(q[2], q[3], al))
    po, so, picks = np.empty(n), np.empty(n), []
    for r in dict.fromkeys(name):
        out = name == r
        q = min(res, key=lambda q: cost(q[2], q[3], ~out))
        po[out], so[out] = q[2][out], q[3][out]
        picks.append(f"{q[0]:.2g}/{q[1]:.2g}")
    rms = lambda q: 100 * np.sqrt(np.nanmean(np.log(q) ** 2))
    show = lambda p, s: f"{np.exp(np.nanmean(np.log(p))):.2f}, {np.exp(np.nanmean(np.log(s))):.2f}  ({rms(p):2.0f}, {rms(s):2.0f})"
    print(f"{label:30s} {best[0]:.3g}, {best[1]:.3g}".ljust(44), "|", show(best[2], best[3]).ljust(36), "|", show(po, so), "| fits", *picks)
