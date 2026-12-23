"""Load programs for the training data: every test is a rope along a path of arcs (pins.PinPath)
whose ends are pulled and whose arcs are laid on or lifted off, in any order.

  straight rope   path with one arc that is never laid on, no pins
  rope over pins  arcs laid on once, then the ends are cycled and pulled to failure
  free bending    no pins, the arcs keep their length and their curvature goes up and down
                  (the shape a rope bent by its ends takes by itself), at low tension
"""
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import warp as wp

from .bend import _smooth
from .damage import cut_fibers
from .pins import PinPath, PinsSim, curve_map, curve_point, curve_start, drive_path, turn_clamps, wrapped
from .record import SectionRecorder
from .solver import SimConfig
from .tensile import QS_CFG, QS_SPEED


@dataclass
class Case:
    """One simulation. Loads in `targets` are fractions of mbl, or strains if by_strain."""
    length: float
    spacing: float                  # distance between recorded planes (m)
    mbl: float                      # reference break load (N)
    path: PinPath | None = None     # None: straight
    pins: bool = True               # False: free bending, `bends` scales the curvature
    mu_pin: float = 0.2
    pull: str = "both"              # "one": the first clamp is held, the rope slides over the pins
    targets: list = field(default_factory=list)   # [hi, lo, hi, lo, ...] before the final pull
    by_strain: bool = False
    bends: list = field(default_factory=list)     # free bending: fractions of the arcs, in order
    preload: float = 0.0            # free bending: tension before bending (fraction of mbl)
    cuts: list = field(default_factory=list)      # [(fiber, height as a fraction of the length)]
    stop_strain: float | None = None   # final pull ends here instead of at failure
    records: int = 150              # records over a pull to about the break strain
    seed: int = 0


@wp.kernel
def shift_along_path(v: wp.array(dtype=wp.vec3), w: wp.array(dtype=float), x_rest: wp.array(dtype=wp.vec3d),
                     s: wp.array(dtype=wp.float64), kappa: wp.array(dtype=wp.float64), n: int, start: wp.vec3d,
                     length: wp.float64, dv0: float, dv1: float):
    """Clamp speed change without an inertial shock (solver.shift_affine_velocity on a path)."""
    i = wp.tid()
    if w[i] == 0.0:
        return
    a = curve_map(x_rest[i], s, kappa, n, start)[3]
    f = float(x_rest[i][2] / length)
    v[i] = v[i] + wp.vec3(0.0, float(wp.sin(a)), float(wp.cos(a))) * (dv0 * (1.0 - f) + dv1 * f)


class ProtocolSim(PinsSim):
    def setup_case(self, case):
        path = case.path or PinPath(0.01, (0.1,))
        self.touch = case.path is not None and case.pins
        self.setup_pins(path, case.mu_pin, 1.0)
        self.lam_fn = None       # bend fraction as a function of the stage time while bending
        self.free = case.path is not None and not case.pins
        self.ck_next = wp.clone(self.ck)
        self.upload(0.0, 0.0)
        self.recorder = SectionRecorder(self, case.spacing)
        self.tick = 0

    def shape(self, lam):
        """Break points, curvatures and start of the path at bend fraction lam: on pins the
        arcs are laid on from their middles, in free bending all of the rope bends at once."""
        c = self.curve
        s, kappa = (c["s"], lam * c["kappa"]) if self.free else (wrapped(c, lam), c["kappa"])
        return s, kappa, curve_start(s, kappa)

    def upload(self, lam, lam_next):
        for l, cs, ck in ((lam, self.cs, self.ck), (lam_next, self.cs_next, self.ck_next)):
            s, kappa, _ = self.shape(l)
            cs.assign(s)
            ck.assign(kappa)

    def bend_to(self, lam, duration):
        b = self.bend
        a = b["lam"]
        b["t"] = 0.0
        self.lam_fn = lambda t: a + (lam - a) * _smooth(t / duration)

    def hold_bend(self):
        self.lam_fn = None
        self.upload(self.bend["lam"], self.bend["lam"])
        self.pin_dx.zero_()

    def set_speed(self, v0, v1):
        b = self.bend
        _, kappa, st = self.shape(b["lam"])
        wp.launch(shift_along_path, self.n_particles,
                  inputs=[self.v, self.w, self.x_rest, self.cs, self.ck, len(kappa), wp.vec3d(*st),
                          self.spec.length, v0 - b["v"][0], v1 - b["v"][1]], device=self.device)
        b["v"] = [v0, v1]

    def _advance_drive(self, dt):
        b = self.bend
        b["u"] = [u + v * dt for u, v in zip(b["u"], b["v"])]
        if self.lam_fn is None:
            return
        b["t"] += dt
        b["lam"] = self.lam_fn(b["t"])
        if not self.touch:
            return
        new = self._centres(b["lam"])
        self.pin_dx.assign((new - self.centres).astype(np.float32))
        self.pin_c.assign(new)
        self.centres = new

    def _drive(self, dt):
        b = self.bend
        s, kappa, st = self.shape(b["lam"])
        st2 = st
        if self.lam_fn is not None:
            nxt = self.lam_fn(b["t"] + dt)
            st2 = self.shape(nxt)[2]
            self.upload(b["lam"], nxt)
        wp.launch(drive_path, self.n_particles,
                  inputs=[self.x, self.x_rest, self.flag, self.vref, self.cs, self.ck, len(kappa),
                          wp.vec3d(*st), self.cs_next, self.ck_next, wp.vec3d(*st2), dt, self.spec.length, b["u"][0], b["u"][1],
                          b["v"][0], b["v"][1], int(self.lam_fn is None)], device=self.device)
        wp.launch(turn_clamps, self.n_segments,
                  inputs=[self.q, self.q_rest, self.clamped_i, self.seg_end, st[2],
                          st[2] + float(np.sum(kappa * np.diff(s)))], device=self.device)

    def _solve_pin(self, pin_c, pin_dx, dt):
        if self.touch:
            super()._solve_pin(pin_c, pin_dx, dt)

    def _substep(self, query_r):
        super()._substep(query_r)
        self.tick += 1
        if self.tick % SectionRecorder.SAMPLE == 0:
            self.recorder.sample()


BEND_SUBSTEPS = 40000     # one full bend, as in pins.run_pins
SETTLE_SUBSTEPS = 4000
FRAME = 100
MAX_RECORDS = 4000


class Stopped(Exception):
    """run_case ended before the case was done; its checkpoint holds the state."""


def save_state(path, sim, log, case, elapsed):
    """The whole state after a step: every warp array of the sim, the drive and all records so far.
    Atomic (tmp file, then rename)."""
    b, path = sim.bend, Path(path)
    out = {f"sim__{k}": v.numpy() for k, v in vars(sim).items() if isinstance(v, wp.array)}
    out.update({f"log__{k}": np.array(v) for k, v in log.items()})
    out.update({f"rec__{k}": np.array(v) for k, v in sim.recorder.rec.items()})
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, case=repr(case), elapsed=elapsed, tick=sim.tick, centres=sim.centres, dissip_total=sim.dissip_total,
             drive=np.array([b["t"], b["lam"], *b["u"], *b["v"]]), **out)
    os.replace(tmp, path)


def load_state(z, sim):
    """Restore a state of save_state into a sim set up for the same case."""
    b = sim.bend
    for k in z.files:
        if k.startswith("sim__"):
            getattr(sim, k[5:]).assign(z[k])
        elif k.startswith("rec__"):
            sim.recorder.rec[k[5:]] = list(z[k])
    sim.tick, sim.centres, sim.dissip_total = int(z["tick"]), z["centres"], z["dissip_total"].copy()
    d = [float(q) for q in z["drive"]]
    b["t"], b["lam"], b["u"], b["v"] = d[0], d[1], d[2:4], d[4:6]


def run_case(spec, case: Case, verbose=False, checkpoint=None, save_every=300.0, stop=None):
    """checkpoint: .npz path; the state goes there every save_every seconds, and a run that finds it
    continues from it. stop: function asked after every step; when true the state is saved and Stopped
    raised. Continuing repeats the load program with the logged loads up to the saved step (no
    simulation), then restores the state, so the program itself needs no saving."""
    cfg = SimConfig(seed=case.seed, iterations=spec.solver_iterations, **QS_CFG)
    sim = ProtocolSim(spec, cfg)
    for fiber, where in case.cuts:
        cut_fibers([fiber], z=where * spec.length)(sim)
    sim.setup_case(case)
    b, rec = sim.bend, sim.recorder
    log = dict(stage=[], u=[], lam=[], load=[], strain=[], n_broken=[], dissip=[])
    gauge = spec.length - 2 * cfg.clamp_len
    max_strain = spec.max_strain or 6.0 * spec.material.break_strain
    n_cut = int(sim.broken.numpy().sum())
    t0 = time.time()

    # load = tension in the pulled leg(s), mean over the planes outside the protected ends
    c = sim.curve
    edge = cfg.clamp_len + cfg.grip_len
    ends = [(edge, c["s"][1]), (c["s"][-2], spec.length - edge)]
    if not sim.touch:
        ends = [(edge, spec.length - edge)]
    elif case.pull == "one":
        ends = ends[1:]
    legs = [np.where((rec.s > lo) & (rec.s < hi))[0] for lo, hi in ends]

    done, n_done, before = None, 0, 0.0
    if checkpoint and Path(checkpoint).exists():
        with np.load(checkpoint) as z:
            done = {k: z[k] for k in z.files if k.startswith("log__")}
            n_done, before = len(z["log__load"]), float(z["elapsed"])
            if str(z["case"]) != repr(case):
                raise ValueError(f"{checkpoint} is the state of another case")
    saved = time.time()

    def step(frames, stage):
        nonlocal saved
        i = len(log["load"])
        if i < n_done:
            for k in log:
                v = done["log__" + k][i]
                log[k].append(v.copy() if np.ndim(v) else v.item())
            b["u"], b["lam"] = list(log["u"][-1]), log["lam"][-1]
            if i == n_done - 1:
                with np.load(checkpoint) as z:
                    load_state(z, sim)
            return log["load"][-1], log["strain"][-1], log["n_broken"][-1]
        for _ in range(frames):
            sim.frame(FRAME)
        F = rec.record()
        s, kappa, st = sim.shape(b["lam"])
        loads = []
        for leg in legs:
            a = np.array([curve_point(q, s, kappa, st)[2] for q in rec.s[leg]])
            loads.append(float(np.mean(F[leg, 1] * np.sin(a) + F[leg, 2] * np.cos(a))))
        load, strain = float(np.mean(loads)), (b["u"][1] - b["u"][0]) / gauge
        nb = int(sim.broken.numpy().sum()) - n_cut
        for k, v in (("stage", stage), ("u", list(b["u"])), ("lam", b["lam"]), ("load", load), ("strain", strain),
                     ("n_broken", nb), ("dissip", sim.dissip_total.copy())):
            log[k].append(v)
        if verbose and len(log["load"]) % 25 == 0:
            print(f"  {stage:5s} lam {b['lam']:.2f} strain {strain:8.4f} load {load:9.1f} N broken {nb:4d} "
                  f"util {rec.rec['util'][-1].max():.2f}  {time.time() - t0:5.0f} s", flush=True)
        if checkpoint:
            ending = stop is not None and stop()
            if ending or time.time() - saved > save_every:
                save_state(checkpoint, sim, log, case, before + time.time() - t0)
                saved = time.time()
            if ending:
                raise Stopped(f"{len(log['load'])} records, strain {strain:.3f}")
        return load, strain, nb

    def bend(lam):
        n = max(int(BEND_SUBSTEPS * abs(lam - b["lam"])), 4000)
        sim.bend_to(lam, n * cfg.dt)
        for _ in range(int(np.ceil(n / FRAME / 10))):
            step(10, "bend")
        sim.hold_bend()
        for _ in range(SETTLE_SUBSTEPS // FRAME // 10):
            step(10, "hold")

    # same rate rule as tensile.run_tensile and pins.run_pins
    ends_speed = min(QS_SPEED * sim.min_wave_speed, max_strain * gauge / (96000 * cfg.dt))
    v = 0.5 * ends_speed
    per_pull = (max_strain / 6.0 if spec.max_strain is None else max_strain) * gauge / (2 * v * cfg.dt * FRAME)
    stride = max(1, int(round(per_pull / case.records)))

    def go(sign):
        sim.set_speed(0.0 if case.pull == "one" else -sign * v, sign * (2 * v if case.pull == "one" else v))

    # Pull to each target in turn; a lower load that the slack rope cannot reach ends at zero travel
    def cycle(targets):
        for k, target in enumerate(targets):
            up = k % 2 == 0
            go(1.0 if up else -1.0)
            while len(log["load"]) < MAX_RECORDS:
                load, strain, nb = step(stride, "up" if up else "down")
                q = strain if case.by_strain else load / case.mbl
                if (up and (q >= target or strain > max_strain)) or (not up and (q <= target or strain <= 0.0)):
                    break
                if up and nb > 0 and load < 0.5 * max(log["load"]):
                    return False
        return True

    if sim.touch:
        bend(1.0)
    alive = True
    if case.bends:
        if case.preload > 0:
            cycle([case.preload])
        sim.set_speed(0.0, 0.0)
        for lam in case.bends:
            bend(lam)
    else:
        alive = cycle(case.targets)
        if alive:
            go(1.0)
            peak, below = 0.0, 0
            while len(log["load"]) < MAX_RECORDS:
                load, strain, nb = step(stride, "pull")
                peak = max(peak, load)
                below = below + 1 if nb > 0 and load < 0.5 * peak else 0
                if below >= 5 or strain > (case.stop_strain or max_strain):
                    break
    out = {k: np.array(q) for k, q in log.items()}
    out.update(rec.arrays())
    out.update(name=spec.name, gauge=gauge, length=spec.length, mbl=case.mbl, stride=stride, seed=case.seed,
               curve_s=c["s"], curve_kappa=c["kappa"], centres=sim.centres, edge=edge, mu_pin=case.mu_pin,
               strand=np.array(spec.strand), break_time=sim.break_time.numpy()[sim.break_time.numpy() >= 0],
               finished=len(log["load"]) < MAX_RECORDS, elapsed=before + time.time() - t0)
    return out
