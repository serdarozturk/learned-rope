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
Creep / rate effects, wet strength loss and temperature are not modelled.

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


# Cold-drawn galvanised wire, grade 1770: yields ~1.55 GPa, 1.77 GPa at ~2 % total strain.
STEEL = Material("steel", E=200e9, G=80e9, density=7850, break_strain=0.02, weibull_m=25,
                 friction=0.15, yield_strain=0.00775, tangent_ratio=0.09, poisson=0.3)
# Nylon 6.6 high-tenacity raw yarn: 0.14 GPa at 4 %, 1.08 GPa at 18.8 % (S-shaped, stiffening).
NYLON_YARN = Material("nylon_yarn", E=3.55e9, G=1.0e9, density=1140, break_strain=0.188, weibull_m=15,
                      friction=0.25, stiffening=17.5, poisson=0.4)
# Effective twisted rope yarn, FITTED to the 6 mm 3-strand rope (average break load 8.3 kN,
# ~20 % elongation at 50 % of break load; Marlow datasheet). Same curve shape as the raw
# yarn, E and break strain fitted: twisting makes rope yarns softer and weaker (0.72 GPa).
NYLON = Material("nylon", E=1.58e9, G=0.5e9, density=1140, break_strain=0.233, weibull_m=15,
                 friction=0.25, stiffening=17.5, poisson=0.4)
# Polyester (PET) high-tenacity raw continuous filament: 14.6 GPa initial, 1.11 GPa at 13.5 %.
POLYESTER_YARN = Material("polyester_yarn", E=14.6e9, G=1.5e9, density=1380, break_strain=0.135,
                          weibull_m=15, friction=0.2, yield_strain=0.03, tangent_ratio=0.44, poisson=0.4)
# Effective rope yarn, FITTED to the 8 mm 8-plait matt (average break 8.7 kN, 1.7 % / 2.8 %
# elongation at 10 % / 20 % of break load, 13 % at break; Marlow datasheet): linear, softer
# and weaker than the raw filament (0.95 GPa at 13.5 %).
POLYESTER = Material("polyester", E=7.0e9, G=1.0e9, density=1380, break_strain=0.135, weibull_m=15,
                     friction=0.2, poisson=0.4)
# Spun staple polyester (rope covers): roughly 0.45 GPa at break, weaker than filament.
POLYESTER_SPUN = Material("polyester_spun", E=6e9, G=1.0e9, density=1380, break_strain=0.10,
                          weibull_m=10, friction=0.3, yield_strain=0.02, tangent_ratio=0.45,
                          poisson=0.4)
# Natural rubber thread: E ~1.5 MPa, mild stiffening, ~500 % at break.
RUBBER = Material("rubber", E=1.5e6, G=0.5e6, density=950, break_strain=5.0, weibull_m=8,
                  friction=0.6, stiffening=0.05, poisson=0.5, ref_length=0.05)
