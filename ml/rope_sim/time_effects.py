"""Rope-level rate and creep terms, added on top of the (rate-independent) learned material.

Both are small and have no fiber-level data worth simulating (docs/notes.md, "Rate and creep
as rope-level terms"), so they are closed-form factors per rope family, not training data.
Inertia is not here: the real-time solver has the real masses.

  uv run python -m rope_sim.time_effects     # compares the creep law with the measurements
"""
from dataclasses import dataclass
from math import exp, log, log10

LN10 = log(10.0)
CREEP_T0 = 1.0           # s; what happens within the first second belongs to the load-strain law


@dataclass(frozen=True)
class TimeEffects:
    relax_gain: float = 0.0     # first fast loading: extra force per increase of the law's force ...
    relax_tau: float = 1.0      # ... dying away with this time (s); src/material/timeEffects.ts uses it
    creep_load: float = 0.0     # creep strain per decade of time / (load / break load)
    creep_strain: float = 0.0   # creep strain per decade of time / current strain (rubber)

    def creep_per_decade(self, load_fraction, strain=0.0):
        return max(self.creep_load * load_fraction + self.creep_strain * strain, 0.0)

    def creep_step(self, creep, load_fraction, strain, dt):
        """Advance the creep strain by dt. Strain-hardening form: no clock per segment, and at
        constant load it is exactly c log10(1 + t / t0). No recovery after unloading."""
        c = self.creep_per_decade(load_fraction, strain)
        if c <= 1e-12:
            return creep
        a = LN10 / c
        # exact solution of d(creep)/dt = exp(-a creep) / (a t0) over the step
        u = a * creep
        if u > 60.0:   # far beyond what this load would ever creep to
            return creep
        return log(exp(u) + dt / CREEP_T0) / a


# Nylon in its first fast loading: fitted to 39 measured drops (tools/pmi_rate_forms.py), checked on
# drops of ropes without knots (tools/lanyard_rate_forms.py). It replaced a stiffness factor (7 % per
# decade of strain rate), which made every drop prediction worse.
# Nylon creep: 0.16 / 0.21 / 0.28 % per decade at 25 / 39 / 45 % of the break load, wet PA6
# sub-rope (Ifremer, archimer 89841, table 3) -> 0.6 % x load fraction. PA6.6 creeps more.
# Polyester creep: 0.10 % per decade, wet sub-rope, load not stated where it is cited; 30 % of
# the break load is ASSUMED. No polyester rate effect was found.
# Rubber creep: 1-2 % of the deflection per decade (unfilled gum natural rubber).
TIME_EFFECTS = {
    "nylon": TimeEffects(relax_gain=1.05, relax_tau=0.046, creep_load=0.006),
    "polyester": TimeEffects(creep_load=0.0033),
    "steel": TimeEffects(),
    "shockcord": TimeEffects(creep_strain=0.015),
}

# Ifremer table 2: load fraction, days, measured time-dependent strain. The slopes above come
# from table 3 (from 15 min on), so these totals also test the choice of CREEP_T0.
NYLON_CREEP_TESTS = [(0.25, 424, 0.011), (0.39, 838, 0.018), (0.45, 405, 0.021),
                     (0.25, 0.125, 0.006), (0.39, 0.125, 0.008), (0.45, 0.125, 0.007)]


def main():
    te = TIME_EFFECTS["nylon"]
    print("load  days      measured %  law %")
    for f, days, meas in NYLON_CREEP_TESTS:
        c, n = 0.0, 400
        for _ in range(n):   # constant load through the incremental form
            c = te.creep_step(c, f, 0.0, days * 86400.0 / n)
        exact = te.creep_per_decade(f) * log10(1.0 + days * 86400.0 / CREEP_T0)
        assert abs(c - exact) < 1e-9, (c, exact)
        print(f"{f:.2f}  {days:8.3f}  {100 * meas:8.2f}  {100 * c:8.2f}")
    # half the steps give the same result; more load creeps further; zero load stands still
    a = te.creep_step(te.creep_step(0.0, 0.3, 0.0, 50.0), 0.3, 0.0, 50.0)
    assert abs(a - te.creep_step(0.0, 0.3, 0.0, 100.0)) < 1e-12
    assert te.creep_step(a, 0.5, 0.0, 10.0) > a and te.creep_step(a, 0.0, 0.0, 10.0) == a
    print("\ncreep after 5 min at 30 % load:", "  ".join(
        f"{k} {100 * v.creep_per_decade(0.3, 1.0 if k == 'shockcord' else 0.0) * log10(301):.2f} %"
        for k, v in TIME_EFFECTS.items()), "(shock cord at 100 % strain)")


if __name__ == "__main__":
    main()
