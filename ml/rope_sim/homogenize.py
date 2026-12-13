"""Rope-level quantities from the fiber-level simulation (homogenization).

The gauge length is cut into slabs a few rope diameters long. For each slab boundary (a
plane normal to the rope axis, fixed in the rest configuration):
  * axial displacement u: mean axial displacement of the particles within +-window of it
  * cut force F: sum over the fiber segments crossing it of their tension times the axial
    component of their direction (fiber-fiber contact forces across the plane are ignored)
Slab strain = (u_right - u_left) / slab length; slab force = mean of its two cut forces.
These are the training samples of the learned rope material: (strain history -> force).
"""
import numpy as np


class SlabProbe:
    def __init__(self, sim, slab_len, window=1.5e-3, margin=2e-3):
        spec, cfg = sim.spec, sim.cfg
        self.p0, self.p1 = sim.np_p0, sim.np_p1
        self.xr = sim.x_rest.numpy().astype(np.float64)
        z = self.xr[:, 2]
        z0, z1 = cfg.clamp_len + margin, spec.length - cfg.clamp_len - margin
        n = max(2, int(round((z1 - z0) / slab_len)))
        self.zb = np.linspace(z0, z1, n + 1)
        self.slab_len = float(self.zb[1] - self.zb[0])
        self.win = [np.where(np.abs(z - b) < window)[0] for b in self.zb]
        za, zc = z[self.p0], z[self.p1]
        lo, hi = np.minimum(za, zc), np.maximum(za, zc)
        self.cross = [np.where((lo < b) & (hi >= b))[0] for b in self.zb]
        self.n_slabs = n

    def measure(self, sim):
        """Returns slab strains (n,), slab forces (n,) in N and the cut forces (n+1,)."""
        x = sim.x.numpy().astype(np.float64)
        T = sim.tension.numpy().astype(np.float64)
        u = np.array([np.mean(x[w, 2] - self.xr[w, 2]) for w in self.win])
        F = np.empty(len(self.zb))
        for j, cs in enumerate(self.cross):
            d = x[self.p1[cs]] - x[self.p0[cs]]
            ln = np.linalg.norm(d, axis=1)
            F[j] = np.sum(T[cs] * np.abs(d[:, 2]) / np.maximum(ln, 1e-12))
        eps = np.diff(u) / np.diff(self.zb)
        return eps, 0.5 * (F[:-1] + F[1:]), F
