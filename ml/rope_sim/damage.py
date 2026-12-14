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


def recovery_profile(res, intact, fiber, frame, length):
    """Tension of a cut fiber along its length at one frame, relative to the same fiber of
    the intact test (same seed) at the same clamp force: (rest distance from the cut (m),
    ratio). The cut segment is found from its rest height (as cut_fibers places it), not
    from the lowest tension, which also picks segments inside the clamps; the same fiber of
    the intact test is the reference because fibers of a rope do not share load equally
    (a braid's cover strands carry far less than its core yarns)."""
    fib = res["fiber"]
    segs = np.where(fib == fiber)[0]
    x0 = res["x"][0]
    z0 = 0.5 * (x0[res["p0"][segs], 2] + x0[res["p1"][segs], 2])
    cut = int(np.argmin(np.abs(z0 - 0.5 * length)))
    F = intact["force"]
    jr = int(np.argmin(np.abs(F[: int(np.argmax(F)) + 1] - res["force"][frame])))
    T = res["tension"][frame][segs]
    T_ref = intact["tension"][jr][segs]
    return z0 - z0[cut], T / np.maximum(T_ref, 1e-9)


def recovery_length(dz, ratio, level=0.9):
    """Mean over the two sides of the distance from the cut at which the cut fiber first
    regains `level` of its intact tension (nan if a side never does)."""
    out = []
    for side in (dz > 0, dz < 0):
        d = np.abs(dz[side])
        r = ratio[side][np.argsort(d)]
        hit = np.nonzero(r > level)[0]
        out.append(np.sort(d)[hit[0]] if len(hit) else np.nan)
    return float(np.mean(out))
