"""Slow pull -> drop: predict the drop tests of PMI (ITRS 2001) from the same ropes' slow-pull curves.

One mass on a massless rope with a figure-8 knot at each end; rope and knots carry the same force,
each on its own measured slow-pull curve. Nothing is fitted. Two predictions per drop: the slow
curve as it is, and times the nylon rate factor of the demo (src/material/timeEffects.ts).
Data and limits: docs/literature.md, "Measured drop tables".

  python3 tools/pmi_drops.py [--all]
"""
import sys
from math import log10

LB, FT, G = 4.44822, 0.3048, 9.81
LOADS = [10, 176, 300, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500]
# elongation of the straight rope from 10 lbf, %
GAUGE = {
    "12.5 static": [0, 1.2, 2.0, 2.8, 5.6, 7.0, 8.4, 9.2, 10.0, 10.8, 11.2, 12.0, 12.6, 13.0],
    "11 static": [0, 1.4, 2.0, 3.6, 6.4, 8.0, 9.4, 10.4, 11.2, 12.0, 12.8],
    "13 low-str": [0, 3.2, 4.6, 6.6, 11.2, 13.2, 15.2, 16.2, 17.2, 18.0],
    "11.6 low-str": [0, 2.4, 3.8, 6.0, 10.2, 12.4, 14.0, 15.0, 16.2, 17.6, 18.8, 20.8],
    "10.6 dynamic": [0, 8.2, 12.8, 18.0, 28.0, 34.0],
}
# knot length from 176 lbf on, mm
KNOT = {
    "12.5 static": [205, 222, 238, 256, 276, 293, 306, 314, 321, 326, 334, 339, 344],
    "11 static": [183, 192, 208, 233, 249, 262, 272, 279, 287, 294],
    "13 low-str": [215, 224, 239, 267, 287, 303, 314, 326, 335, 344, 351, 358, 367],
    "11.6 low-str": [175, 188, 204, 235, 253, 270, 284, 294, 303, 311, 318],
    "10.6 dynamic": [198, 222, 255, 306, 334, 363, 383, 403],
}
# rope, weight lbf, fall ft, rope ft, test, peak lbf, max stretch % of the loaded length (None: not read)
DROPS = [
    ("12.5 static", 176, 5, 20, 92, 1383, 4.9), ("12.5 static", 176, 5, 20, 131, 1292, 4.2),
    ("12.5 static", 176, 10, 20, 97, 2180, 7.5), ("12.5 static", 176, 10, 20, 132, 2046, 8.3),
    ("12.5 static", 176, 10, 10, 100, 2961, 11.0), ("12.5 static", 176, 20, 20, 101, 3426, None),
    ("12.5 static", 176, 20, 20, 133, 3176, 12.4),
    ("11 static", 176, 5, 20, 134, 1096, 5.7), ("11 static", 176, 10, 20, 135, 1979, 8.5),
    ("11 static", 176, 20, 20, 14, 3314, 13.0), ("11 static", 176, 20, 20, 136, 3106, 11.4),
    ("13 low-str", 176, 5, 20, 143, 1067, 7.9), ("13 low-str", 176, 10, 20, 114, 1695, 10.2),
    ("13 low-str", 176, 10, 20, 144, 1593, 10.6), ("13 low-str", 176, 20, 20, 119, 2695, 13.9),
    ("13 low-str", 176, 20, 20, 145, 2434, 13.6), ("13 low-str", 176, 16, 8, 123, 3982, 20.6),
    ("11.6 low-str", 176, 5, 20, 75, 1090, 6.8), ("11.6 low-str", 176, 5, 20, 140, 1067, 7.5),
    ("11.6 low-str", 176, 10, 20, 80, 1819, 10.4), ("11.6 low-str", 176, 10, 20, 141, 1646, 9.9),
    ("11.6 low-str", 176, 10, 10, 83, 2682, 14.0), ("11.6 low-str", 176, 20, 20, 84, 2901, 13.3),
    ("11.6 low-str", 176, 20, 20, 142, 2605, 13.9), ("11.6 low-str", 176, 16, 8, 88, 4138, 16.4),
    ("10.6 dynamic", 176, 5, 20, 137, 623, 11.0), ("10.6 dynamic", 176, 10, 20, 138, 893, 16.2),
    ("10.6 dynamic", 176, 19, 19, 139, 1312, 24.1),
    ("12.5 static", 500, 5, 20, 34, 3131, 9.1), ("12.5 static", 500, 5, 20, 146, 2917, 7.8),
    ("12.5 static", 500, 10, 20, 39, 5126, 9.6), ("12.5 static", 500, 10, 20, 152, 5045, 10.5),
    ("11 static", 500, 5, 20, 147, 2957, 8.8), ("13 low-str", 500, 5, 20, 57, 2534, 8.2),
    ("13 low-str", 500, 5, 20, 148, 2514, 9.5), ("11.6 low-str", 500, 5, 20, 48, 2595, 11.7),
    ("11.6 low-str", 500, 5, 20, 149, 2612, 9.1), ("11.6 low-str", 500, 10, 20, 53, 4197, 11.0),
    ("11.6 low-str", 500, 10, 20, 151, 4173, 13.3),
]


def lin(x, xs, ys):
    """Interpolated; past the last point on the last slope."""
    i = 1
    while i < len(xs) - 1 and x > xs[i]:
        i += 1
    return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])


class Rope:
    def __init__(self, name, weight, length, knot0=0.10):
        """length: rope with knots, hanging with the weight on (m). knot0: ASSUMED stretch of a
        knot from no load to 176 lbf (the report's knot curves start there)."""
        g, k = GAUGE[name], KNOT[name]
        self.f = [0.0] + [q * LB for q in LOADS[1:]]
        ng, nk = len(g), len(k)
        e = [q / 100 for q in g]
        slack = k[0] / 1000 / (1 + knot0)
        n = min(ng, nk + 1)
        kn = [slack] + [q / 1000 for q in k[:n - 1]]
        w = weight * LB
        kw = 2 * lin(w, self.f[:n], kn)
        self.l0 = (length - kw) / (1 + lin(w, self.f[:ng], e))     # straight rope, no load
        self.f = self.f[:n]
        self.x = [self.l0 * e[i] + 2 * (kn[i] - slack) for i in range(n)]
        self.rest, self.length, self.w = lin(w, self.f, self.x), length, w
        self.fmax = self.f[-1]

    def force(self, x):
        return max(lin(x, self.x, self.f), 0.0) if x > 0 else 0.0

    def work(self, x, n=2000):
        return sum(self.force((i + 0.5) * x / n) for i in range(n)) * x / n


def nylon_rate(r):
    return 1.0 if r <= 1e-3 else 1 + min(0.07 * log10(r / 1e-3), 0.24)


def drop(rope, fall, rate=False):
    """(peak force N, max stretch as a share of the loaded length)"""
    m, dt = rope.w / G, 2e-5
    x, t, peak, fac = rope.rest - fall, 0.0, 0.0, 1.0
    v = 0.0
    if x < 0:
        v = (2 * G * -x) ** 0.5
        x = 0.0
    while v >= 0:
        if rate:
            fac = nylon_rate(x / rope.length / max(t, 0.1))
        f = fac * rope.force(x)
        peak = max(peak, f)
        v += (G - f / m) * dt
        x += v * dt
        t += dt
    return peak, (x - rope.rest) / rope.length


def main():
    rows = []
    print("rope          kg  ff  | peak kN: meas  slow  rate | stretch %: meas  slow  rate | energy the slow curve holds")
    for name, w, h, L, test, F, s in DROPS:
        r = Rope(name, w, L * FT)
        a, b = drop(r, h * FT), drop(r, h * FT, True)
        F *= LB
        share = None
        if s:
            d = s / 100 * r.length
            # work of the slow curve up to the measured lowest point, over what the fall put in
            share = r.work(r.rest + d) / (r.w * (h * FT + d))
        rows.append((name, w, h / L, F, s, a, b, share, max(a[0], b[0]) > r.fmax))
        print(f"{name:12s} {w * LB / G:4.0f} {h / L:4.2f} |  {F / 1e3:12.2f} {a[0] / 1e3:5.2f} {b[0] / 1e3:5.2f} |"
              f"  {s if s else float('nan'):12.1f} {100 * a[1]:5.1f} {100 * b[1]:5.1f} |"
              f" {100 * share if share else float('nan'):5.0f} %{'  past the curve' if rows[-1][-1] else ''}")
    print("\nmean ratio to measured      n | peak: slow  rate | stretch: slow  rate | energy")
    def mean(q):
        q = [v for v in q if v is not None]
        return sum(q) / len(q)
    groups = [("all", rows)] + [(f"fall factor {f}", [r for r in rows if r[2] == f]) for f in (0.25, 0.5, 1.0, 2.0)] \
        + [(n, [r for r in rows if r[0] == n]) for n in GAUGE]
    for label, g in groups:
        print(f"{label:24s} {len(g):4d} |      {mean([r[5][0] / r[3] for r in g]):5.2f} {mean([r[6][0] / r[3] for r in g]):5.2f} |"
              f"         {mean([100 * r[5][1] / r[4] if r[4] else None for r in g]):5.2f} {mean([100 * r[6][1] / r[4] if r[4] else None for r in g]):5.2f} |"
              f" {mean([r[7] for r in g]):5.2f}")
    if "--all" in sys.argv:
        print("\nassumed knot stretch below 176 lbf: mean peak ratio, slow curve")
        for k0 in (0.0, 0.10, 0.25):
            print(f"  {k0:.2f}: {mean([drop(Rope(d[0], d[1], d[3] * FT, k0), d[2] * FT)[0] / (d[5] * LB) for d in DROPS]):.3f}")


if __name__ == "__main__":
    main()
