"""Fiber material presets (SI units), calibrated to published fiber/yarn data.

Each rope is made of fibers (wires or yarns) modelled as Cosserat rods. Axial law per segment:
  * elastic, optionally strain-stiffening: T = EA * e * (1 + stiffening * e^2)
  * optional plasticity with linear hardening: yields at `yield_strain`, after that the
    tangent stiffness is `tangent_ratio` * E (plastic strain changes the rest length)
  * breaks when the total strain exceeds a per-segment break strain drawn from a Weibull
    distribution. `break_strain` is the mean for a fiber of length `ref_length`; shorter
    segments are stronger (weakest-link size effect), so the result does not depend on
    the discretisation. Yarn data is usually measured on a 250 mm gauge (ASTM D885).
  * `poisson` thins the fiber as it stretches (contact radius r0 * (1+eps)^-poisson);
    rubber (0.5) keeps its volume, which lets a braided sheath close down on the core.
  * optional rate-independent hysteresis: `slip_fraction` of the stiffness in a Jenkins
    (spring + slider) branch that slips beyond `slip_strain` (closed loop every cycle).
Creep / rate effects, recovery of the set over time, wet strength loss and temperature are
not modelled.

Sources (see docs/calibration.md for the rope-level comparison):
  steel: wire grade 1770 MPa (EN 12385 / EN 10264 grades), ductile cold-drawn wire.
  nylon 6.6 HT yarn: tenacity 9.3-10.5 g/dtex, 18.8 % elongation at break, stress at 4 %
    elongation 1.25-2.0 cN/dtex (US 10364515 B2 / LU100697 B1 tyre-cord yarn data).
  polyester HT yarn: ~81 cN/tex, 13.5 % elongation (PMC8037231); initial modulus ~120 g/d
    (Avient PET fibre sheet).
  spun polyester cover yarn and rubber thread: typical handbook values (no datasheet found).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    name: str
    E: float               # Young's modulus (Pa)
    G: float               # shear modulus (Pa)
    density: float         # kg/m^3
    break_strain: float    # mean total strain at break for a fiber of ref_length
    weibull_m: float       # Weibull shape: high = uniform strength, low = scattered
    friction: float        # Coulomb friction coefficient against other fibers
    stiffening: float = 0.0
    yield_strain: float = 0.0     # 0 = no plasticity
    tangent_ratio: float = 1.0    # post-yield tangent stiffness / E
    poisson: float = 0.0
    ref_length: float = 0.25      # length the break strain statistics refer to (m)
    # Rate-independent hysteresis (Jenkins element in parallel with the main spring): a
    # fraction `slip_fraction` of the stiffness sits in a branch that slips once its strain
    # exceeds `slip_strain`, giving a closed loop on every cycle (friction-like loss).
    slip_fraction: float = 0.0
    slip_strain: float = 0.0
    # Bending at the fiber surface counted towards breaking (phase 2a): a segment also breaks
    # when the elastic law at (axial elastic strain + bend_factor * r * |change of curvature|)
    # reaches its break stress. 1 = elastic bending of a solid fiber; a yarn (filament bundle
    # whose filaments slip) or a ductile wire bent plastically counts less. 0 = axial only.
    bend_factor: float = 0.0
    # Correlation length of the fiber strength along its length (m), phase 2a. The Weibull
    # break strain is drawn once per link of this length (random phase per fiber) instead of
    # once per segment. 0 = per segment. Per segment, a zone of a few segments is far
    # stronger than a whole fiber (weakest-link scaling down to ~1 mm), which hid the overload
    # next to a cut strand or at a clamp.
    strength_length: float = 0.0

    @property
    def hardening(self) -> float:
        """Plastic hardening modulus / E for the return mapping."""
        t = self.tangent_ratio
        return t / (1.0 - t) if t < 1.0 else 1e9

    def stress_at(self, eps: float) -> float:
        """Monotonic uniaxial stress (Pa) at total strain eps, for checking against data."""
        y, t = self.yield_strain, self.tangent_ratio
        if y > 0 and eps > y:
            e_el = y + t * (eps - y)
        else:
            e_el = eps
        return self.E * e_el * (1 + self.stiffening * e_el ** 2)


# Bend factors (phase 2a, FITTED, phenomenological) to the efficiency of a rope bent 180 deg
# over a pin, peak / (2 x straight break), vs D/d: wire rope 1 - 0.5/sqrt(D/d) (WRTB;
# Horigome & Endo 2016 eq. 1); fibre rope 1 - 0.585 (D/d)^-0.669 (Horigome & Endo 2016,
# HMPE/PBO, measured) and 65/72.5/75/80/82.5 % at D/d 1/2/3/5/8 (Cortland Plasma sling
# table, HMPE). All fibre-rope sources are HMPE: polyester and nylon inherit them.
# Cold-drawn galvanised wire, grade 1770: yields ~1.55 GPa, 1.77 GPa at ~2 % total strain.
STEEL = Material("steel", E=200e9, G=80e9, density=7850, break_strain=0.02, weibull_m=25,
                 friction=0.15, yield_strain=0.00775, tangent_ratio=0.09, poisson=0.3,
                 bend_factor=0.01)
# bend_factor 0.02 -> 0.01 at 4 solver iterations (2026-12-14): the converged solver resolves
# the wire bending better. No single factor fits the wire-rope curve (notes "Steel bend
# factor at 4 iterations"): too strong at D/d 1, too weak at D/d 4.


def steel_grade(grade_mpa, name=None):
    """Cold-drawn wire of another tensile grade, same curve shape as STEEL: yield at 0.876 of the
    tensile strength, same post-yield tangent, break strain where the stress reaches the grade."""
    y = STEEL.yield_strain * grade_mpa / 1770.0
    t = STEEL.tangent_ratio
    brk = y + (grade_mpa * 1e6 / STEEL.E - y) / t
    from dataclasses import replace
    return replace(STEEL, name=name or f"steel_{grade_mpa}", yield_strain=y, break_strain=brk)


# Nylon 6.6 high-tenacity raw yarn: 0.14 GPa at 4 %, 1.08 GPa at 18.8 % (S-shaped, stiffening).
NYLON_YARN = Material("nylon_yarn", E=3.55e9, G=1.0e9, density=1140, break_strain=0.188, weibull_m=15,
                      friction=0.25, stiffening=17.5, poisson=0.4)
# Effective twisted rope yarn, FITTED to two sources:
#  * monotonic: 6 mm 3-strand rope (average break 8.3 kN, ~20 % elongation at 50 % of break
#    load; Marlow datasheet); break strain 0.27 (with the plastic set the fiber stress at a
#    given total strain is lower than in the elastic fit, so the break strain is higher).
#  * cyclic: bedding-in of nylon rope (Weller et al. 2015, 10 cycles 0.4-20 % MBL): permanent
#    set on first loading (yield 0.3 %, post-yield tangent 0.32 E), the bedded rope is ~3x
#    stiffer than on first loading (strain range ~4 %, Krd ~ 0.45 F% + 1.55), and a
#    friction-like loop (Jenkins branch, 20 % of the stiffness, slips beyond 0.4 %) gives
#    ~10 % energy loss per bedded cycle. Strong stiffening because the elastic strain is now
#    only part of the total.
# Refitted in phase 1g for the measured rope lay of 4.4 D (Halabi et al. 2023; was 3.3 D):
# the longer lay makes the rope stiffer, so E 5.0 -> 3.7 GPa, tangent 0.32 -> 0.45, break
# strain 0.27 -> 0.23 (docs/notes.md, phase 1g). The previous fit is NYLON_LAY33. Bedded loss
# ~14-16 % per cycle from the internal dissipation (phase 1h); the loop area read ~0 because
# it is biased by the mass-scaled dynamics.
# Phase 2a: break strain 0.23 -> 0.245 with the bend term on (bend_factor 0.9), which also
# reads the strands straightening under straight tension: back to the 8.3 kN of the datasheet.
# bend_factor refitted at the quasi-static speed (2026-12-13): 0.9 -> 0.55 (notes "Bend
# factors at QS speed"); the straight break rises ~2 %, still inside the free-length band.
NYLON = Material("nylon", E=3.7e9, G=0.5e9, density=1140, break_strain=0.245, weibull_m=15,
                 friction=0.25, stiffening=120.0, yield_strain=0.003, tangent_ratio=0.45,
                 poisson=0.4, slip_fraction=0.2, slip_strain=0.004, bend_factor=0.55)
NYLON_LAY33 = Material("nylon_lay33", E=5.0e9, G=0.5e9, density=1140, break_strain=0.27,
                       weibull_m=15, friction=0.25, stiffening=120.0, yield_strain=0.003,
                       tangent_ratio=0.32, poisson=0.4, slip_fraction=0.2, slip_strain=0.004)
# Previous monotonic-only fit (no set, no loop), kept for comparison.
NYLON_ELASTIC = Material("nylon_elastic", E=1.58e9, G=0.5e9, density=1140, break_strain=0.233,
                         weibull_m=15, friction=0.25, stiffening=17.5, poisson=0.4)
# Polyester (PET) high-tenacity raw continuous filament: 14.6 GPa initial, 1.11 GPa at 13.5 %.
POLYESTER_YARN = Material("polyester_yarn", E=14.6e9, G=1.5e9, density=1380, break_strain=0.135,
                          weibull_m=15, friction=0.2, yield_strain=0.03, tangent_ratio=0.44, poisson=0.4)
# Effective rope yarn, FITTED to the 8 mm 8-plait matt (average break 8.7 kN, 1.7 % / 2.8 %
# elongation at 10 % / 20 % of break load, 13 % at break; Marlow datasheet): linear, softer
# and weaker than the raw filament (0.95 GPa at 13.5 %).
# bend_factor refitted at the quasi-static speed (2026-12-13): 0.45 -> 0.25 (the old fit
# was made at a pull speed that overstated the strength; notes "Bend factors at QS speed").
# Cyclic refit (2026-12-18, open item 12, scripts/tune_polyester.py): a new braided polyester
# rope keeps about half its strain as set after a first loading (Feng et al. 2024, JMSE 12(8)
# 1435: 4.86 % at 35 % MBS, 2.53 % left at 1 % MBS after a 3 h hold). Set on first loading
# (yield 0.3 %, post-yield tangent 0.5 E; E 7 -> 15.5 GPa, near the raw filament, so the first
# loading curve stays) and a friction-like loop (Jenkins branch, 10 % of the stiffness, slips
# beyond 0.4 %; half of nylon's, polyester cord being less lossy than nylon). 8 mm 8-plait:
# 4.5 % at 35 %, 2.1 % left, first cycle loses 56 %, bedded cycles ~7-11 %; break 8.7 kN.
# bend_factor 0.25 -> 0.15: the bend term's stress scales with E. Over a pin, seed 0, D/d
# 1 / 2 / 4 / 8: 0.66 / 0.62 / 0.80 / 0.94 of straight (elastic fit 0.70 / 0.76 / 0.83 / 0.90;
# its 5-seed means 0.64 / 0.60 / 0.74 / 0.90).
POLYESTER = Material("polyester", E=15.5e9, G=1.0e9, density=1380, break_strain=0.135, weibull_m=15,
                     friction=0.2, yield_strain=0.003, tangent_ratio=0.5, poisson=0.4,
                     slip_fraction=0.1, slip_strain=0.004, bend_factor=0.15)
# The previous, elastic fit (no set, no loop), kept for comparison and for the shock cord sheath.
POLYESTER_ELASTIC = Material("polyester_elastic", E=7.0e9, G=1.0e9, density=1380, break_strain=0.135,
                             weibull_m=15, friction=0.2, poisson=0.4, bend_factor=0.25)
# Spun staple polyester (rope covers): roughly 0.45 GPa at break, weaker than filament.
POLYESTER_SPUN = Material("polyester_spun", E=6e9, G=1.0e9, density=1380, break_strain=0.10,
                          weibull_m=10, friction=0.3, yield_strain=0.02, tangent_ratio=0.45,
                          poisson=0.4, bend_factor=0.25)
# Natural rubber thread: mild stiffening, ~500 % at break. Rate-independent hysteresis
# (Jenkins branch, 35 % of the stiffness, slips at +-15 % strain) gives ~15 % energy loss per
# cycle to 100 % on the 8 mm shock cord, measured from the internal dissipation (phase 1h; the
# phase 1f fit, 15 % / +-15 %, read ~14 % from the loop area but dissipated only ~6.5 %).
# Target ~15 %, PROVISIONAL: 27 % from one used 19 mm bungee-jumping cord (Fabris et al. 2012),
# 12-20 % for braided elastic cords from an unverified summary. E refitted to keep 48-70 N at
# 100 % (Marlow). No Mullins softening: the first cycle is only slightly lossier.
RUBBER = Material("rubber", E=2.7e6, G=0.6e6, density=950, break_strain=5.0, weibull_m=8,
                  friction=0.6, stiffening=0.05, poisson=0.5, ref_length=0.05,
                  slip_fraction=0.35, slip_strain=0.15)
