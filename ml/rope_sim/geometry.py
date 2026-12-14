"""Fiber layouts for the rope types.

Every builder returns a RopeSpec: a list of fiber centerlines (polylines along +z)
with a radius and a strand id per fiber. The rope axis is z, from 0 to `length`.
Small gaps (GAP) keep the initial geometry free of interpenetration.
"""
from dataclasses import dataclass, field

import numpy as np

from .materials import Material, NYLON, POLYESTER, RUBBER, STEEL

GAP = 1.06


@dataclass
class RopeSpec:
    name: str
    material: Material
    length: float
    fibers: list = field(default_factory=list)     # (n, 3) arrays
    radii: list = field(default_factory=list)
    strand: list = field(default_factory=list)     # strand id per fiber (for colouring)
    materials: list = field(default_factory=list)  # Material per fiber
    area_scale: list = field(default_factory=list)  # load-bearing area / (pi r^2) per fiber
    max_strain: float | None = None                # tensile test limit (default 6x break strain)
    # constraint iterations per substep the tests use: stiff ropes (steel, polyester) are not
    # converged with one (break load ~6-10 % low; notes "Load measurement")
    solver_iterations: int = 1

    def add(self, pts, r, strand, material: Material | None = None, area_scale=1.0):
        self.fibers.append(np.asarray(pts, dtype=np.float64))
        self.radii.append(float(r))
        self.strand.append(int(strand))
        self.materials.append(material or self.material)
        self.area_scale.append(float(area_scale))

    def linear_mass(self, fibers=None):
        """Mass per metre of rope (kg/m), optionally for a subset of fiber indices."""
        idx = range(len(self.fibers)) if fibers is None else fibers
        m = 0.0
        for i in idx:
            path = np.sum(np.linalg.norm(np.diff(self.fibers[i], axis=0), axis=1))
            m += self.materials[i].density * np.pi * self.radii[i] ** 2 * self.area_scale[i] * path
        return m / self.length

    def match_mass(self, target, fibers=None):
        """Scale the load-bearing area of `fibers` so the rope's mass per metre equals `target`.

        A simulated yarn is a solid circle in contact; a real yarn bundle packs differently,
        so the cross-section that carries load (and mass) is fitted to the datasheet weight.
        Returns the applied factor.
        """
        idx = list(range(len(self.fibers))) if fibers is None else list(fibers)
        rest = [i for i in range(len(self.fibers)) if i not in idx]
        own = self.linear_mass(idx)
        other = self.linear_mass(rest) if rest else 0.0
        k = (target - other) / own
        for i in idx:
            self.area_scale[i] *= k
        return k

    def diameter(self):
        r_out = max(np.max(np.linalg.norm(f[:, :2], axis=1)) + r for f, r in zip(self.fibers, self.radii))
        return 2 * r_out


def _z(n, length):
    return np.linspace(0.0, length, n)


def _helix(z, R, lay, phase, hand):
    phi = phase + hand * 2 * np.pi * z / lay
    return np.stack([R * np.cos(phi), R * np.sin(phi), z], -1)


def _around(center, z, R, lay, phase, hand):
    """Helix of radius R wound around a curved centerline (frame from radial/binormal)."""
    t = np.gradient(center, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    radial = center.copy()
    radial[:, 2] = 0
    nr = np.linalg.norm(radial, axis=1, keepdims=True)
    radial = np.where(nr > 1e-12, radial / np.maximum(nr, 1e-12), np.array([1.0, 0, 0]))
    radial -= t * np.sum(radial * t, axis=1, keepdims=True)
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    binormal = np.cross(t, radial)
    psi = phase + hand * 2 * np.pi * z / lay
    return center + R * (np.cos(psi)[:, None] * radial + np.sin(psi)[:, None] * binormal)


def steel_cable(length=0.06, seg=1.2e-3, r=0.5e-3, lay=0.023, core_r=None, gap=None):
    """1x7 wire strand: straight core wire (radius core_r, default r) and 6 helical outer wires
    at helix radius (core_r + r) * gap.

    A radial gap lets the outer wires settle onto the core under load, which costs strand
    stiffness (structural stretch). Real steel strand is laid tight on the core; use a gap just
    above the value at which neighbouring outer wires would touch (their cross-section in a
    plane normal to the axis is stretched by 1/cos(lay angle)), or a slightly larger core
    wire as ASTM A416 requires for prestressing strand. gap=None picks that tight value;
    the old GAP = 1.06 made a 9.3 mm strand 20 % too soft (docs/notes.md, phase 1e).
    """
    core_r = core_r or r
    if gap is None:
        gap = tight_strand_gap(r, core_r, lay)
    spec = RopeSpec("steel_cable_1x7", STEEL, length)
    n = int(round(length / seg)) + 1
    z = _z(n, length)
    spec.add(np.stack([np.zeros(n), np.zeros(n), z], -1), core_r, 0)
    for k in range(6):
        spec.add(_helix(z, (core_r + r) * gap, lay, k * np.pi / 3, +1), r, 1 + k)
    return spec


def tight_strand_gap(r, core_r, lay, clearance=0.003):
    """Smallest helix-radius factor for which neighbouring outer wires of a 1x7 strand stay
    `clearance` (relative) apart, never below 1 + clearance."""
    gap = 1.0 + clearance
    for _ in range(20):  # fixed point: the lay angle depends on the helix radius
        R = (core_r + r) * gap
        cos_a = lay / np.hypot(lay, 2 * np.pi * R)
        # chord between neighbouring wire centres is R; they need 2 r / cos_a
        gap = max(1.0 + clearance, (1.0 + clearance) * 2 * r / cos_a / (core_r + r))
    return gap


def three_strand(length=0.06, seg=1.2e-3, r=0.4e-3, rope_lay=0.022, strand_lay=0.012):
    """Twisted 3-strand rope (Z lay), each strand 7 yarns twisted the other way (S lay)."""
    spec = RopeSpec("rope_3strand_nylon", NYLON, length)
    n = int(round(length / seg)) + 1
    z = _z(n, length)
    r_strand = 3 * r * GAP
    R = r_strand * 2 / np.sqrt(3) * GAP
    for s in range(3):
        c = _helix(z, R, rope_lay, s * 2 * np.pi / 3, +1)
        spec.add(c, r, s)
        for k in range(6):
            spec.add(_around(c, z, 2 * r * GAP, strand_lay, k * np.pi / 3, -1), r, s)
    return spec


def braided(length=0.06, seg=1.2e-3, r=0.45e-3, r_core=0.45e-3, lay=0.03, carriers=4,
            core_lay=None, core_material=None, cover_material=None):
    """Kernmantle-like: 7-yarn twisted core inside a 1-over-1 braided sheath (2 x carriers)."""
    spec = RopeSpec("braid_polyester", POLYESTER, length)
    n = int(round(length / seg)) + 1
    z = _z(n, length)
    core_lay = core_lay or 10 * lay
    spec.add(np.stack([np.zeros(n), np.zeros(n), z], -1), r_core, 0, core_material)
    for k in range(6):
        spec.add(_helix(z, 2 * r_core * GAP, core_lay, k * np.pi / 3, +1), r_core, 0, core_material)
    _braid_sheath(spec, z, 3 * r_core * GAP, r, lay, carriers, first_strand=1, material=cover_material)
    return spec


def _braid_sheath(spec, z, core_outer, r, lay, carriers, first_strand, material=None):
    """1-over-1 braid of 2 x carriers yarns around a core of radius core_outer."""
    d = r * 1.15                       # radial over/under amplitude
    R = core_outer + r + d + 0.1e-3
    w = 2 * np.pi / lay
    # Resample z: segments of about the core's length along the yarn path, and at least
    # 8 points per over/under wave (period lay / carriers in z).
    length = z[-1]
    seg = z[1] - z[0]
    path = np.sqrt(1 + (w * R) ** 2)
    n = int(max(length * path / seg, 8 * length * carriers / lay)) + 1
    z = np.linspace(0.0, length, n)
    # Crossings of the two carrier sets fall at carriers*w*z = pi/2 + k*pi; alternate over/under.
    wave = np.cos(carriers * w * z - np.pi / 2)
    for k in range(carriers):
        phi = 2 * np.pi * k / carriers + w * z
        rr = R + d * wave
        spec.add(np.stack([rr * np.cos(phi), rr * np.sin(phi), z], -1), r, first_strand, material)
    for k in range(carriers):
        phi = 2 * np.pi * k / carriers + np.pi / carriers - w * z
        rr = R - d * wave
        spec.add(np.stack([rr * np.cos(phi), rr * np.sin(phi), z], -1), r, first_strand + 1, material)


def elastic_cord(length=0.06, seg=1.0e-3, r=0.7e-3, lay=0.08, sheath_lay=0.009, sheath=True, core=True,
                 sheath_r=0.3e-3, core_material=None, sheath_material=None):
    """Bungee: 7 rubber strands inside a steep polyester braid.

    The braid yarns are ~2x longer than the cord, so the sheath is slack at first and locks
    once the cord has stretched ~100 %: soft rubber stretch, then a hard stop.
    The braid can only close down because the rubber thins as it stretches (poisson 0.5).
    """
    spec = RopeSpec("elastic_cord_rubber", RUBBER, length, max_strain=3.0)
    n = int(round(length / seg)) + 1
    z = _z(n, length)
    if core_material is not None:
        spec.material = core_material
    if core:
        spec.add(np.stack([np.zeros(n), np.zeros(n), z], -1), r, 0)
        for k in range(6):
            spec.add(_helix(z, 2 * r * GAP, lay, k * np.pi / 3, +1), r, 0)
    if sheath:
        _braid_sheath(spec, z, 3 * r * GAP, sheath_r, sheath_lay, 4, first_strand=1,
                      material=sheath_material or POLYESTER)
    return spec


ROPES = {
    "steel": steel_cable,
    "rope3": three_strand,
    "braid": braided,
    "elastic": elastic_cord,
}
