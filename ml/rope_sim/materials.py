"""Fiber material presets (SI units).

Each rope is made of fibers (wires or yarns) that are modelled as Cosserat rods.
Fibers are elastic up to a per-segment break strain drawn from a Weibull
distribution, so a bundle fails progressively the way real ropes do.
Plasticity (steel yielding, nylon creep) is not modelled yet.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    name: str
    E: float              # Young's modulus of the fiber (Pa)
    G: float              # shear modulus (Pa)
    density: float        # kg/m^3
    break_strain: float   # mean strain at which a fiber segment breaks
    weibull_m: float      # Weibull shape: high = uniform strength, low = scattered
    friction: float       # Coulomb friction between fibers
    stiffening: float = 0.0  # tension = EA * eps * (1 + stiffening * eps^2)


STEEL = Material("steel", E=200e9, G=80e9, density=7850, break_strain=0.0089,
                 weibull_m=20, friction=0.15)
NYLON = Material("nylon", E=2.5e9, G=0.8e9, density=1140, break_strain=0.18,
                 weibull_m=8, friction=0.25)
POLYESTER = Material("polyester", E=8e9, G=2.5e9, density=1380, break_strain=0.12,
                     weibull_m=10, friction=0.2)
RUBBER = Material("rubber", E=1.5e6, G=0.5e6, density=1100, break_strain=4.0,
                  weibull_m=6, friction=0.6, stiffening=0.05)
