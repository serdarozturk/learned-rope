"""Fiber material presets (SI units).

Each rope is made of fibers (wires or yarns) modelled as Cosserat rods. Axial law per segment:
  * elastic, optionally strain-stiffening: T = EA * e * (1 + stiffening * e^2)
  * optional plasticity with linear hardening: yields at `yield_strain`, after that the
    tangent stiffness is `tangent_ratio` * E (plastic strain changes the rest length)
  * breaks when the total strain exceeds a per-segment break strain drawn from a Weibull
    distribution. `break_strain` is the mean for a fiber of length `ref_length`; shorter
    segments are stronger (weakest-link size effect), so the result does not depend on
    the discretisation.
  * `poisson` thins the fiber as it stretches (contact radius r0 * (1+eps)^-poisson);
    rubber (0.5) keeps its volume, which lets a braided sheath close down on the core.
Creep / rate effects are not modelled.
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
    ref_length: float = 0.05      # length the break strain statistics refer to (m)

    @property
    def hardening(self) -> float:
        """Plastic hardening modulus / E for the return mapping."""
        t = self.tangent_ratio
        return t / (1.0 - t) if t < 1.0 else 1e9


# Cold-drawn steel wire: yields ~1.5 GPa, ~1.8 GPa at ~2 % total strain.
STEEL = Material("steel", E=200e9, G=80e9, density=7850, break_strain=0.02, weibull_m=20,
                 friction=0.15, yield_strain=0.0075, tangent_ratio=0.11, poisson=0.3)
# Twisted nylon yarn: soft after ~5 %, breaks ~18 %.
NYLON = Material("nylon", E=2.5e9, G=0.8e9, density=1140, break_strain=0.18, weibull_m=8,
                 friction=0.25, yield_strain=0.05, tangent_ratio=0.45, poisson=0.4)
POLYESTER = Material("polyester", E=8e9, G=2.5e9, density=1380, break_strain=0.12, weibull_m=10,
                     friction=0.2, yield_strain=0.03, tangent_ratio=0.55, poisson=0.4)
RUBBER = Material("rubber", E=1.5e6, G=0.5e6, density=1100, break_strain=4.0, weibull_m=6,
                  friction=0.6, stiffening=0.05, poisson=0.5)
