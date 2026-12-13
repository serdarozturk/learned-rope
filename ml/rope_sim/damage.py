"""Pre-existing damage for phase 2a: fibers cut before the test."""
import numpy as np


def cut_fibers(fibers, z=None):
    """Returns a prepare(sim) hook that cuts each listed fiber at rest height z (default:
    mid length) by marking the segment there as broken (its two halves stay gripped at the
    clamps and can only regain load through friction with the other fibers)."""
    def prepare(sim):
        zc = 0.5 * sim.spec.length if z is None else z
        xr = sim.x_rest.numpy()
        mid_z = 0.5 * (xr[sim.np_p0, 2] + xr[sim.np_p1, 2])
        fib = sim.fiber.numpy()
        br = sim.broken.numpy()
        cut = []
        for f in fibers:
            segs = np.where(fib == f)[0]
            s = int(segs[np.argmin(np.abs(mid_z[segs] - zc))])
            br[s] = 1
            cut.append(s)
        sim.broken.assign(br)
        sim.cut_segments = np.array(cut)
    return prepare


def recovery_profile(res, fiber, frame):
    """Tension of a cut fiber along its length at one frame, relative to the mean tension
    of the intact fibers at the same height: (distance from the cut (m), ratio)."""
    fib = res["fiber"]
    T = res["tension"][frame]
    x = res["x"][frame]
    segs = np.where(fib == fiber)[0]
    zc = 0.5 * (x[res["p0"][segs], 2] + x[res["p1"][segs], 2])
    cut = segs[np.argmin(T[segs])]
    z_cut = 0.5 * (x[res["p0"][cut], 2] + x[res["p1"][cut], 2])
    others = np.where(~np.isin(fib, res["cut_fibers"]))[0]
    zo = 0.5 * (x[res["p0"][others], 2] + x[res["p1"][others], 2])
    ref = np.array([np.mean(T[others][np.abs(zo - z) < 2e-3]) for z in zc])
    return zc - z_cut, T[segs] / np.maximum(ref, 1e-9)
