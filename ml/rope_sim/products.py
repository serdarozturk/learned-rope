"""Real rope products used to calibrate the simulator, with their published data.

Each product: a builder that scales the fiber-level geometry to the product's diameter and
matches its mass per metre, plus the datasheet targets with sources.
"""
from dataclasses import dataclass, field

from . import geometry as g
from .materials import NYLON, POLYESTER, POLYESTER_SPUN, RUBBER, STEEL

GAP = g.GAP
KGF = 9.80665


@dataclass
class Target:
    name: str
    source: str
    url: str
    diameter_mm: float
    mass_g_per_m: float
    min_break_kN: float | None = None
    avg_break_kN: float | None = None
    # (fraction of break load, elongation) pairs, e.g. (0.5, 0.20)
    elongation_at_load: list = field(default_factory=list)
    elongation_at_break: float | None = None
    # (elongation, min N, max N), for shock cord
    load_at_elongation: tuple | None = None
    notes: str = ""


def steel_1x7_3mm(length):
    # wire radius from the datasheet mass (35 g/m) rather than the nominal 3 mm
    r = 0.444e-3
    return g.steel_cable(length=length, seg=1.2e-3, r=r, lay=0.023)


def nylon_3strand_6mm(length):
    # rope radius 3 mm = r_strand * (1 + GAP * 2/sqrt3), r_strand = 3 * r * GAP
    r_strand = 3.0e-3 / (1 + GAP * 2 / 3 ** 0.5)
    r = r_strand / (3 * GAP)
    spec = g.three_strand(length=length, seg=1.2e-3, r=r, rope_lay=0.020, strand_lay=0.012)
    spec.name = "nylon_3strand_6mm"
    spec.match_mass(23e-3)
    return spec


CORE_MASS_FRACTION = 0.55   # assumption: datasheet gives only the total mass


def polyester_8plait_8mm(length):
    spec = g.braided(length=length, seg=1.2e-3, r=0.45e-3, r_core=0.75e-3, lay=0.030, carriers=4,
                     core_lay=0.06, core_material=POLYESTER, cover_material=POLYESTER_SPUN)
    spec.name = "polyester_8plait_matt_8mm"
    core = [i for i, s in enumerate(spec.strand) if s == 0]
    cover = [i for i, s in enumerate(spec.strand) if s != 0]
    spec.match_mass(40e-3 * CORE_MASS_FRACTION, core)
    spec.match_mass(40e-3, cover)
    return spec


SHOCK_CORE_MASS_FRACTION = 0.75   # assumption


def shockcord_8mm(length):
    # sheath lay chosen so the braid locks just past 100 % extension (datasheet: nominal 100 %)
    spec = g.elastic_cord(length=length, seg=1.0e-3, r=1.05e-3, lay=0.08, sheath_lay=0.008,
                          sheath_r=0.25e-3, core_material=RUBBER, sheath_material=POLYESTER)
    spec.name = "shockcord_8mm"
    spec.max_strain = 2.5
    core = [i for i, s in enumerate(spec.strand) if s == 0]
    cover = [i for i, s in enumerate(spec.strand) if s != 0]
    spec.match_mass(48e-3 * SHOCK_CORE_MASS_FRACTION, core)
    spec.match_mass(48e-3, cover)
    return spec


PRODUCTS = {
    "steel": (steel_1x7_3mm, Target(
        "3 mm 1x7 galvanised steel strand", "GS Products (retail listing)",
        "https://www.gsproducts.co.uk/3mm-1-7-galv-wire/",
        diameter_mm=3.0, mass_g_per_m=35.0, min_break_kN=886 * KGF / 1000,
        notes="Weak source: retail page, construction label inconsistent (1x7 / 1x17). With 35 g/m "
              "a 1770 MPa wire bundle can only reach ~7.9 kN, so the listed load implies a higher grade.")),
    "rope3": (nylon_3strand_6mm, Target(
        "6 mm 3-strand nylon", "Marlow Ropes datasheet (BS EN ISO 1140)",
        "https://shop.marlowropes.com/content/files/datasheets/defence/datasheets%20with%20iso%2014001/3%20strand%20nylon%20ma%20da%202024.pdf",
        diameter_mm=6.0, mass_g_per_m=23.0, min_break_kN=7.36, avg_break_kN=850 * KGF / 1000,
        elongation_at_load=[(0.5, 0.20)],
        notes="'Nylon will stretch by about 20% at 50% of its breakload'.")),
    "braid": (polyester_8plait_8mm, Target(
        "8 mm polyester 8-plait matt (filament core, spun cover)", "Marlow Ropes datasheet MA-DA-006",
        "https://www.shopusa.marlowropes.com/content/files/datasheets/arboriculture/8%20plait%20matt%20ma%20da%20006.pdf",
        diameter_mm=8.0, mass_g_per_m=40.0, min_break_kN=8.0, avg_break_kN=8.7,
        elongation_at_load=[(0.1, 0.017), (0.2, 0.028)], elongation_at_break=0.13,
        notes="Elongation is for a bedded-in rope. Core/cover mass split is assumed (55/45).")),
    "elastic": (shockcord_8mm, Target(
        "8 mm polyester-covered shock cord (natural rubber core)", "Marlow Ropes datasheet MA-DA-014",
        "https://www.shopusa.marlowropes.com/content/files/datasheets/arboriculture/standard%20shockcord%20poly%20ma%20da%20014%20.pdf",
        diameter_mm=8.0, mass_g_per_m=48.0, load_at_elongation=(1.0, 48.0, 70.0),
        notes="Nominal extension 100 %; no breaking load published. Core/cover mass split assumed (75/25).")),
}
