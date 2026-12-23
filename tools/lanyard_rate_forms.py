"""The rate forms fitted on PMI's knotted ropes (tools/pmi_rate_forms.py), unchanged, on ropes WITHOUT
knots: the spliced lanyards of 1976 and the nylon of 1945 (docs/literature.md, "Spliced lanyards").

The slow curves are not tabulated there, so each is taken as F = k e^p, with k and p
  1976: from NBS's own peaks, calculated from the slow pull by energy (six per sample);
  1945: from the break load, the stretch at break and the energy the paper gets from its slow curve.

  python tools/lanyard_rate_forms.py      # needs numpy (ml/.venv)
"""
import numpy as np

LBF, LB, FT, G, DT = 4.44822, 0.453592, 0.3048, 9.81, 5e-5
# name, rows (length ft, weight lb, measured lbf, calculated from pull 1, from pull 2)
NYLON = [
    ("1/2 in nylon", [(6, 250, 2597, 3319, 2729), (6, 350, 3896, 4560, 3726), (8, 250, 2277, 2754, 2287),
                      (8, 350, 3130, 3823, 3152), (10, 250, 1910, 2371, 1999), (10, 350, 3143, 3322, 2786)]),
    ("5/8 in nylon", [(6, 250, 2565, 3314, 3363), (6, 350, 3410, 4429, 4341), (8, 250, 2465, 2737, 2826),
                      (8, 350, 3145, 3692, 3698), (10, 250, 2330, 2359, 2474), (10, 350, 2930, 3212, 3257)]),
]
POLY = ("1/2 in polyester", [(8, 250, 3762, 3610, 3617), (10, 250, 3483, 3154, 3176), (10, 350, 4582, 4147, 4163)])

FORMS = {
    "slow curve": lambda S, dS, r, q: (S, q),
    "today's factor": lambda S, dS, r, q: (S * 1.24, q),
    "S (1 + 0.63 r^0.5)": lambda S, dS, r, q: (S * (1 + 0.63 * max(r, 0) ** 0.5), q),
    "relaxing 1.05 dS, 46 ms": lambda S, dS, r, q: (S + (q + 1.05 * dS) / (1 + DT / 0.0464),) + ((q + 1.05 * dS) / (1 + DT / 0.0464),),
    "0.15 S + friction 6 %": lambda S, dS, r, q: None,
}


def static_peak(k, p, m, L, fall):
    """peak by energy: k L e^(p+1)/(p+1) = m g (fall + L e)"""
    lo, hi = 0.0, 3.0
    for _ in range(60):
        e = (lo + hi) / 2
        if k * L * e ** (p + 1) / (p + 1) < m * G * (fall + L * e):
            lo = e
        else:
            hi = e
    return k * e ** p


def drop(form, k, p, m, L, fall, W, stop=np.inf):
    """peak force and stretch; ends early at the force `stop`"""
    x, v, S, q, top = 0.0, (2 * G * fall) ** 0.5, 0.0, 0.0, 0.0
    fr = 0.0
    while v > 0:
        S1 = k * (x / L) ** p
        if form is FORMS["0.15 S + friction 6 %"]:
            fr = min(fr + 6 * W * v / L * DT, 0.06 * W)
            F = 1.15 * S1 + fr
        else:
            F, q = form(S1, S1 - S, v / L, q)
        S, top = S1, max(top, F)
        if F >= stop:
            return top, x / L, True
        v += (G - F / m) * DT
        x += v * DT
    return top, x / L, False


def fit(rows, col):
    """k, p from the calculated peaks"""
    best = (9e9,)
    for p in np.linspace(1, 4, 61):
        # one k per p: scan on a log grid, refined
        lo, hi = np.log(1e3), np.log(1e7)
        for _ in range(4):
            for lk in np.linspace(lo, hi, 15):
                c = np.mean([np.log(static_peak(np.exp(lk), p, w * LB, l * FT, 6 * FT) / (q * LBF)) ** 2
                             for l, w, q in [(r[0], r[1], r[col]) for r in rows]])
                if c < best[0]:
                    best = (c, np.exp(lk), p)
            lk, d = np.log(best[1]), (hi - lo) / 10
            lo, hi = lk - d, lk + d
    return best


print("mean calculated / measured peak (nothing fitted to the measured drops)")
for name, rows in NYLON + [POLY]:
    for col in (3, 4):
        c, k, p = fit(rows, col)
        W = max(r[col] for r in rows) * LBF * 1.3
        line = []
        for f in FORMS.values():
            q = [drop(f, k, p, r[1] * LB, r[0] * FT, 6 * FT, W)[0] / (r[2] * LBF) for r in rows]
            line.append(f"{np.exp(np.mean(np.log(q))):.2f}")
        print(f"{name:17s} pull {col - 2}: F = {k / 1e3:6.1f} kN e^{p:.2f} (NBS's peaks to {100 * c ** 0.5:.1f} %) | "
              + ", ".join(f"{n} {q}" for n, q in zip(FORMS, line)))

print("\n1945 nylon: weight (lb) that just breaks it in a fall of twice the length; measured 278-328")
FB, EB = 4200 * LBF, 0.527
for ft, est in ((5, 247), (10, 249)):
    E = est * LB * G * (2 * ft * FT + EB * ft * FT)
    p = FB * EB * ft * FT / E - 1
    out = []
    for n, f in FORMS.items():
        lo, hi = 50.0, 1200.0
        for _ in range(18):
            w = (lo + hi) / 2
            t, e, broke = drop(f, FB / EB ** p, p, w * LB, ft * FT, 2 * ft * FT, FB, FB)
            if broke:
                hi = w
            else:
                lo = w
        t, e, _ = drop(f, FB / EB ** p, p, hi * LB, ft * FT, 2 * ft * FT, FB, FB)
        out.append(f"{n} {w:.0f} (at {100 * e:.0f} %)")
    print(f"  {ft} ft, e^{p:.2f}: " + ", ".join(out))
