"""Real rope products used to calibrate the simulator, with their published data.

Each product: a builder that scales the fiber-level geometry to the product's diameter and
matches its mass per metre, plus the datasheet targets with sources.
"""
from dataclasses import dataclass, field, replace

from . import geometry as g
from .materials import NYLON, POLYESTER, POLYESTER_ELASTIC, POLYESTER_SPUN, RUBBER, STEEL, steel_grade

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
    # Fibre-rope break loads are measured with spliced eyes (ISO 2307) and fail at the splice;
    # the simulation (protected ends) gives the free-length strength = datasheet / efficiency.
    # Efficiency band (low, high); None for steel strand (break load of the strand itself).
    termination_eff: tuple | None = None
    notes: str = ""


# Eye-splice efficiency of fibre ropes: 0.85-1.0. Weak: commercial guidance 85-95 % (not test
# data); Milne & McLaren 2006 (Sports Eng. 9, 3-strand pre-stretched polyester, 4 tucks):
# 63 % (6 mm), 83 % (12 mm), ~100 % (8 mm, reference rope from another batch).
SPLICE_EFF = (0.85, 1.0)


def steel_1x7_3mm(length):
    # wire radius from the datasheet mass (35 g/m) rather than the nominal 3 mm
    r = 0.444e-3
    return g.steel_cable(length=length, seg=1.2e-3, r=r, lay=0.023)


def _with_material(spec, mat):
    spec.material = mat
    spec.materials = [mat for _ in spec.materials]
    return spec


STIFF_ITERATIONS = 4   # steel, polyester, shock cord: converged from 4 (notes "Load measurement")


def _correlate(spec, length):
    """Fiber strength varies over `length` (about a lay length) instead of per segment: a
    weak spot of a yarn is longer than one 1-2 mm segment, and per-segment strength let a
    short overloaded stretch next to a cut hide among stronger segments (notes, phase 2a)."""
    spec.materials = [replace(m, strength_length=length) for m in spec.materials]
    spec.material = replace(spec.material, strength_length=length)
    return spec


# Lay lengths of the steel strands are not in the datasheets; assumed within the usual range
# for guy and prestressing strand (~12-18 x diameter), checked by scripts/lay_sensitivity.py.
GUY_LAY_FACTOR = 14.0
PC_LAY_FACTOR = 16.0


def guy_strand_5mm(length, grade=1500):
    """CSA G12 galvanised 1x7 guy strand, 5 mm, 7 x 1.70 mm wires (15.9 mm2 metallic area).
    Wire area from the datasheet wire diameter; the zinc coating adds mass but no strength."""
    spec = g.steel_cable(length=length, seg=1.5e-3, r=0.85e-3, lay=GUY_LAY_FACTOR * 5.0e-3)
    spec.name = f"guy_strand_5mm_g{grade}"
    spec.solver_iterations = STIFF_ITERATIONS
    return _correlate(_with_material(spec, steel_grade(grade)), GUY_LAY_FACTOR * 5.0e-3)


def pc_strand_9_3mm(length, grade=1770):
    """Bekaert prEN 10138-3 7-wire prestressing strand Y1770S7, 9.3 mm, 52 mm2, 406 g/m.
    Centre wire 1.6 % larger than the outer wires (ASTM A416 Table 3: 0.051 mm at 9.5 mm)."""
    core_ratio = 1.016
    r = (52e-6 / 3.141592653589793 / (6 + core_ratio ** 2)) ** 0.5
    spec = g.steel_cable(length=length, seg=2.0e-3, r=r, lay=PC_LAY_FACTOR * 9.3e-3, core_r=r * core_ratio)
    spec.name = f"pc_strand_9_3mm_y{grade}"
    spec.solver_iterations = STIFF_ITERATIONS
    return _correlate(_with_material(spec, steel_grade(grade)), PC_LAY_FACTOR * 9.3e-3)


NYLON_ROPE_LAY = 4.4 * 6.0e-3   # was 0.020 (3.3 D, assumed) until phase 1g


def nylon_3strand_6mm(length):
    # rope radius 3 mm = r_strand * (1 + GAP * 2/sqrt3), r_strand = 3 * r * GAP
    r_strand = 3.0e-3 / (1 + GAP * 2 / 3 ** 0.5)
    r = r_strand / (3 * GAP)
    # rope lay 4.4 D: measured on 4 and 8 mm 3-strand nylon by Halabi et al. 2023 (Sci Rep,
    # Fig. 2: 18 mm at 4 mm, 35 mm at 8 mm; another maker). Strand (yarn) lay not measured.
    spec = g.three_strand(length=length, seg=1.2e-3, r=r, rope_lay=NYLON_ROPE_LAY, strand_lay=0.012)
    spec.name = "nylon_3strand_6mm"
    spec.match_mass(23e-3)
    return _correlate(spec, NYLON_ROPE_LAY)


CORE_MASS_FRACTION = 0.55   # assumption: datasheet gives only the total mass


def polyester_8plait_8mm(length):
    spec = g.braided(length=length, seg=1.2e-3, r=0.45e-3, r_core=0.75e-3, lay=0.030, carriers=4,
                     core_lay=0.06, core_material=POLYESTER, cover_material=POLYESTER_SPUN)
    spec.name = "polyester_8plait_matt_8mm"
    core = [i for i, s in enumerate(spec.strand) if s == 0]
    cover = [i for i, s in enumerate(spec.strand) if s != 0]
    spec.match_mass(40e-3 * CORE_MASS_FRACTION, core)
    spec.match_mass(40e-3, cover)
    spec.solver_iterations = STIFF_ITERATIONS
    return _correlate(spec, 0.030)


SHOCK_CORE_MASS_FRACTION = 0.75   # assumption
# Sheath without the fibre bending term (phase 2a): the fine braid bends sharply around the
# core as it locks, which the bending term read as damage (-27 % straight break); there are
# no bend data for shock cord to fit it to.
# E lowered from 7.0 to 4.1 GPa at the same break strain: ~0.55 GPa (~40 cN/tex), textile
# instead of high-tenacity rope polyester. Assumed, picked to bring the 8 mm break down to
# Robline's 1.11 kN; it did not get there (1.84 -> 1.44 kN on the sections, 1.99 on the
# clamp). The break load of the shock cord is NOT validated (notes, "known gap").
# From the elastic polyester fit: the shock cord data were made with it (the rope polyester got
# a set and a loop later, open item 12).
SHOCK_SHEATH = replace(POLYESTER_ELASTIC, name="polyester_sheath", E=4.1e9, bend_factor=0.0)


# Marlow standard shock cord (MA-DA-014): diameter mm -> (g/m, load at 100 % min N, max N)
SHOCKCORD_TABLE = {3: (7, 7, 11), 4: (12.5, 13, 20), 5: (20, 20, 33), 6: (33, 27, 40),
                   7: (40, 35, 50), 8: (48, 48, 70), 10: (77, 80, 120)}


def shockcord(length, d_mm=8):
    """Shock cord of diameter d_mm: the 8 mm construction scaled geometrically, mass per
    metre matched to the Marlow table. (Real cords change the number of plaits with size.)"""
    k = d_mm / 8.0
    # sheath lay chosen so the braid locks just past 100 % extension (datasheet: nominal 100 %)
    spec = g.elastic_cord(length=length, seg=1.0e-3 * k, r=1.05e-3 * k, lay=0.08 * k,
                          sheath_lay=0.008 * k, sheath_r=0.25e-3 * k,
                          core_material=RUBBER, sheath_material=SHOCK_SHEATH)
    spec.name = f"shockcord_{d_mm:g}mm"
    spec.max_strain = 2.5
    mass = SHOCKCORD_TABLE[d_mm][0] * 1e-3
    core = [i for i, s in enumerate(spec.strand) if s == 0]
    cover = [i for i, s in enumerate(spec.strand) if s != 0]
    spec.match_mass(mass * SHOCK_CORE_MASS_FRACTION, core)
    spec.match_mass(mass, cover)
    # the stiff fine sheath on the soft core is not converged at 1 iteration: single sections
    # scatter 30-90 % past sheath lock; at 4 their mean is within ~4 % of 16 iterations
    # (notes, "Shock cord past sheath lock")
    spec.solver_iterations = STIFF_ITERATIONS
    return _correlate(spec, 0.008 * k)   # sheath braid pitch: the sheath breaks


def shockcord_8mm(length):
    return shockcord(length, 8)


PRODUCTS = {
    "steel": (guy_strand_5mm, Target(
        "5 mm 1x7 galvanised guy strand, grade 1500 (CSA G12)", "Super Metal Products datasheet",
        "https://www.supermetalproducts.ca/files/Guy%20Strand%20Wire.pdf",
        diameter_mm=5.0, mass_g_per_m=130.0, min_break_kN=22.5,
        notes="7 x 1.70 mm wires, 15.9 mm2 metallic area. Across all sizes and grades of the CSA table the "
              "minimum breaking load is 94-95 % of area x grade. Mass includes the zinc coating (not "
              "matched; the wire area is). Lay length assumed 14 x d. Replaces an earlier 3 mm retail listing.")),
    "rope3": (nylon_3strand_6mm, Target(
        "6 mm 3-strand nylon", "Marlow Ropes datasheet (BS EN ISO 1140)",
        "https://shop.marlowropes.com/content/files/datasheets/defence/datasheets%20with%20iso%2014001/3%20strand%20nylon%20ma%20da%202024.pdf",
        diameter_mm=6.0, mass_g_per_m=23.0, min_break_kN=7.36, avg_break_kN=850 * KGF / 1000,
        elongation_at_load=[(0.5, 0.20)], termination_eff=SPLICE_EFF,
        notes="'Nylon will stretch by about 20% at 50% of its breakload'.")),
    "braid": (polyester_8plait_8mm, Target(
        "8 mm polyester 8-plait matt (filament core, spun cover)", "Marlow Ropes datasheet MA-DA-006",
        "https://www.shopusa.marlowropes.com/content/files/datasheets/arboriculture/8%20plait%20matt%20ma%20da%20006.pdf",
        diameter_mm=8.0, mass_g_per_m=40.0, min_break_kN=8.0, avg_break_kN=8.7,
        elongation_at_load=[(0.1, 0.017), (0.2, 0.028)], elongation_at_break=0.13,
        termination_eff=SPLICE_EFF,
        notes="Elongation is for a bedded-in rope. Core/cover mass split is assumed (55/45).")),
    "elastic": (shockcord_8mm, Target(
        "8 mm polyester-covered shock cord (natural rubber core)", "Marlow Ropes datasheet MA-DA-014",
        "https://www.shopusa.marlowropes.com/content/files/datasheets/arboriculture/standard%20shockcord%20poly%20ma%20da%20014%20.pdf",
        diameter_mm=8.0, mass_g_per_m=48.0, load_at_elongation=(1.0, 48.0, 70.0),
        notes="Nominal extension 100 %; no breaking load published. Core/cover mass split assumed (75/25).")),
}
