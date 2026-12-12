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
    max_strain: float | None = None                # tensile test limit (default 6x break strain)

    def add(self, pts, r, strand, material: Material | None = None):
        self.fibers.append(np.asarray(pts, dtype=np.float64))
        self.radii.append(float(r))
        self.strand.append(int(strand))
        self.materials.append(material or self.material)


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


def steel_cable(length=0.06, seg=1.2e-3, r=0.5e-3, lay=0.023):
    """1x7 wire strand: straight core wire and 6 helical outer wires."""
    spec = RopeSpec("steel_cable_1x7", STEEL, length)
    n = int(round(length / seg)) + 1
    z = _z(n, length)
    spec.add(np.stack([np.zeros(n), np.zeros(n), z], -1), r, 0)
    for k in range(6):
        spec.add(_helix(z, 2 * r * GAP, lay, k * np.pi / 3, +1), r, 1 + k)
    return spec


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


def braided(length=0.06, seg=1.2e-3, r=0.45e-3, r_core=0.45e-3, lay=0.03, carriers=4):
    """Kernmantle-like: 7-yarn parallel core inside a 1-over-1 braided sheath (2 x carriers)."""
    spec = RopeSpec("braid_polyester", POLYESTER, length)
    n = int(round(length / seg)) + 1
    z = _z(n, length)
    spec.add(np.stack([np.zeros(n), np.zeros(n), z], -1), r_core, 0)
    for k in range(6):
        spec.add(_helix(z, 2 * r_core * GAP, 10 * lay, k * np.pi / 3, +1), r_core, 0)
    _braid_sheath(spec, z, 3 * r_core * GAP, r, lay, carriers, first_strand=1)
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


def elastic_cord(length=0.06, seg=1.0e-3, r=0.7e-3, lay=0.08, sheath_lay=0.009, sheath=True, core=True):
    """Bungee: 7 rubber strands inside a steep polyester braid.

    The braid yarns are ~2x longer than the cord, so the sheath is slack at first and locks
    once the cord has stretched ~100 %: soft rubber stretch, then a hard stop.
    The braid can only close down because the rubber thins as it stretches (poisson 0.5).
    """
    spec = RopeSpec("elastic_cord_rubber", RUBBER, length, max_strain=3.0)
    n = int(round(length / seg)) + 1
    z = _z(n, length)
    if core:
        spec.add(np.stack([np.zeros(n), np.zeros(n), z], -1), r, 0)
        for k in range(6):
            spec.add(_helix(z, 2 * r * GAP, lay, k * np.pi / 3, +1), r, 0)
    if sheath:
        _braid_sheath(spec, z, 3 * r * GAP, 0.3e-3, sheath_lay, 4, first_strand=1, material=POLYESTER)
    return spec


ROPES = {
    "steel": steel_cable,
    "rope3": three_strand,
    "braid": braided,
    "elastic": elastic_cord,
}
