"""How much of a short drop test is the knots: the first drop of the 10 mm 3-strand nylon hawser
(docs/literature.md, "Nine drops": 100 kg, 0.8 m fall on 0.8 m, 7.6 kN, 140 ms rise) with our nylon
laws, with and without a figure-8 knot at each end. The knot is the measured one of PMI's 10 mm
static rope (20.0 kN, the hawser 20.4 kN); ASSUMED: same knot, and its stretch below 176 lbf (k0).

  python3 tools/knot_drop.py curves.json     # curves.json from tools/first_loading.ts
"""
import json
import sys

from pmi_drops import G, LB, LOADS, lin

KNOT_MM = [177, 192, 206, 231, 247, 257, 266, 274, 281, 286]
KNOT_F = [0.0] + [q * LB for q in LOADS[1:11]]


def drop(law, scale, knots, k0=0.10, inside=False, fac=1.0, m=100.0, length=0.8, fall=0.8):
    """peak kN, rise ms, share of the energy at the lowest point that went into the knots"""
    slack = 0.177 / (1 + k0)
    kx = [0.0] + [q / 1000 - slack for q in KNOT_MM]
    l0 = length - (2 * slack if knots and inside else 0)
    fs = [fac * scale * max(t, 0) for t in law["T"]]
    kn = [2 * lin(f, KNOT_F, kx) if knots else 0.0 for f in fs]
    xs = [i / 1000 * l0 + k for i, k in enumerate(kn)]
    x, v, t, dt, j = 0.0, (2 * G * fall) ** 0.5, 0.0, 2e-5, 0
    while v >= 0:
        while j < len(xs) - 2 and xs[j + 1] < x:
            j += 1
        f = fs[j] + (fs[j + 1] - fs[j]) * (x - xs[j]) / (xs[j + 1] - xs[j])
        v += (G - f / m) * dt
        x += v * dt
        t += dt
    w = [0.5 * (fs[i] + fs[i + 1]) for i in range(j)]
    in_knots = sum(q * (kn[i + 1] - kn[i]) for i, q in enumerate(w))
    return f / 1e3, 1000 * t, in_knots / sum(q * (xs[i + 1] - xs[i]) for i, q in enumerate(w))


for key, law in json.load(open(sys.argv[1])).items():
    for name, scale in (("mass per metre", 68e-3 / law["mu"]), ("break load", 20.4e3 / law["mbl"])):
        for label, kw in (("no knots", dict(knots=False)), ("knots inside the 0.8 m", dict(knots=True, inside=True)),
                          ("knots on top of it", dict(knots=True)), ("  same, k0 = 0.5", dict(knots=True, k0=0.5))):
            p, r, s = drop(law, scale, **kw)
            q = drop(law, scale, fac=1.24, **kw)[0]
            print(f"{key:14s} by {name:14s} {label:23s}: {p:5.2f} kN ({q:5.2f} with the rate factor), rise {r:3.0f} ms, knots take {100 * s:3.0f} %")
