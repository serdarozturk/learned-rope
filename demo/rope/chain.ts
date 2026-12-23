// A single rope as a chain of point masses (classic physics preview).
//
// Each substep: predict with gravity, then solve all segment constraints of the chain at once
// (XPBD with compliance = 1 / secant stiffness of the material law, assembled into a
// tridiagonal system and solved directly with the Thomas algorithm). A direct solve keeps the
// rope from stretching like rubber when a heavy weight hangs on very light segments, which
// plain Gauss-Seidel XPBD cannot do at these mass ratios. Ropes only pull: slack segments are
// inactive. Segments break when their tension exceeds a Weibull-distributed strength.
//
// Later the material law is replaced by the learned model and the solver moves to WebGPU.
import { RopeMaterial, bendEfficiency, bendMoment, gamma, mulberry32 } from './materials';
import { creepStep, RATE_T_MIN, rateFactorStep, stiffnessFactor } from '../../src/material/timeEffects';

export const G = 9.81;
export const FOLD_GAP = 2;   // rope diameters between the neighbours of a node (Chain.foldStop)
export const FOLD_GAP_SEG = 0.64;   // at most this share of the segment length (a turn of ~143 deg)
// s after a break in which the rest of the rope does not break (Chain.breakHold)
export const BREAK_HOLD = 0.1;
export const BEND_LOSS = 0.02;   // s, damping time of the bending moment (Chain.damp; assumed)
export const ACTIVE_PASSES = 12;   // of the active-set loop in Chain.solve, at most
export const WRAP_BEND = [1.3, 2.1];   // rad, see Chain.wrapBend
export const WRAP_EI = 0.05;     // N m^2, a stiffer rope (steel) has bending next to a bar only once let go (same)
export const WRAP_STIFF_T = 20;  // N, and only below about this tension
export const WRAP_LOSS_T = 20;   // N, tension above which the bending loss is off next to a bar (Chain.damp)
// The rope against itself (Chain.selfContacts)
export const SELF_RELAX = 0.8;   // share of a contact's correction applied per pass (Jacobi)
export const SELF_OPEN = 0.2;    // m/s at which an overlap already there opens, at least
export const SELF_BACK = 0.2;    // share of it that opens per substep, if that is faster
export const SELF_MU = 0.25;     // rope on rope friction (assumed: as polyester-covered rope on metal)
export const weightSide = (kg: number) => Math.cbrt(kg / 7850);   // steel block side (m)
/** A round bar: along z (x, y its axis, z0..z1 its extent), or with `vertical` a pole along y
 *  (then x, y are its axis in x and z, and z0..z1 its extent in y). All bar code works in the
 *  bar's frame: in-plane coordinates x and V (y or z), axial A (z or y); see barAxes. */
export interface Bar { x: number; y: number; r: number; z0: number; z1: number; mu: number; vertical?: boolean }
/** offsets of the bar frame's second in-plane coordinate (V) and its axis (A) in a node's xyz */
export const barAxes = (b: Bar): [number, number] => (b.vertical ? [2, 1] : [1, 2]);
const wrapPi = (a: number) => a - 2 * Math.PI * Math.round(a / (2 * Math.PI));   // to [-pi, pi]

/** Stiffness floor of a learned law (N per unit strain): the smallest secant of its first-loading
 * curve from the strain where the force reaches 0.1 % of the mbl up to 30 % of the mbl. The
 * secant at that first strain alone (as before) is the floor of a stiffening rope (steel), but on
 * a softening one it overrides the law: the shock cord's first loading flattens (rubber core,
 * sheath still slack), its secant at 20 % strain is ~1/10 of the small-strain one, and the
 * floored chain held a 225 kg block at 0.35 kN where the law gives 0.03 kN. */
export function stiffnessFloor(mat: RopeMaterial) {
  let e = 1e-3;
  while (mat.tension(e) < 1e-3 * mat.mbl && e < 1) e *= 2;
  let k = mat.tension(e) / e;
  for (let i = 0; i < 40 && mat.tension(e) < 0.3 * mat.mbl && e < 3; i++) {
    e *= 1.25;
    k = Math.min(k, mat.tension(e) / e);
  }
  return k;
}

export class Chain {
  n: number;                  // nodes
  x: Float64Array; p: Float64Array; v: Float64Array;   // positions, substep start, velocities
  mass: Float64Array; w: Float64Array;                  // node mass, inverse mass (0 = pinned)
  pinned: Uint8Array;
  L0: Float64Array;           // segment rest lengths
  broken: Uint8Array;
  strength: Float64Array;     // N
  bendFactor: Float64Array;   // strength factor from bending over a bar (1: straight), see bend()
  private barAt: Int16Array; private ang: Float64Array;
  tension: Float64Array;      // N, last substep
  epsMax: Float64Array;       // largest strain each segment has reached
  epsSet: Float64Array;       // its permanent set
  // loading history for history-dependent (learned) laws: direction, strain at the last
  // reversal and the extreme strain since then
  dir: Int8Array; epsRev: Float64Array; private epsExt: Float64Array; private epsF: Float64Array;
  // Rope-level time effects (mat.time). The rate factor comes from the mean strain rate of the
  // current cycle (strain gained in the last loading leg over the time since that leg began), not
  // the instantaneous rate: the measured effect is a stiffer cycle at a shorter period, and an
  // instantaneous rate falls to zero at every turning point, which took the effect away at the
  // peak and turned it into a loading-only dashpot (drop test: peak +1 % instead of ~+9 %,
  // first-catch loss 57 -> 66 %). The mean rate is continuous at the turn and decays while the
  // rope rests, so a rope that settles on an unloading leg does not stay stiffer for ever.
  // The leg starts at the time of the extreme itself, not at its detection a reversalTol later
  // (from the detection time the first step of every leg read tol / h and jumped to the cap).
  // The mean is taken over at least RATE_T_MIN, and the factor rises at once but falls only
  // slowly (rateFactorStep): swinging within a cycle, it kept a settled block oscillating
  // (open item 17).
  // creep: strain that shifts the strain the material law sees.
  rate: Float64Array; creep: Float64Array; rateFactor: Float64Array;
  private tExt: Float64Array; private legE0: Float64Array; private legT0: Float64Array;
  time = 0;
  peakBeforeBreak = 0;        // highest tension up to the first break (N)
  private over: Uint8Array;   // consecutive substeps above strength
  peak = 0;                   // highest segment tension seen (N)
  brokeAt = -1;               // first segment that broke
  held = -1;                  // node held by the mouse
  heldTarget = [0, 0, 0];
  // The hand is a stiff spring with a force cap, not a kinematic point: a kinematic hand is
  // infinitely strong, and a mouse move of a few cm on a rope holding a weight pulled 6-18 kN
  // (any rope broke; steel from a 5 cm move). A person pulls at most about body weight; past
  // that the rope slides through the hand. Folded into the held node's implicit step:
  // inertia m/h^2 |x - x~|^2 plus k/2 |x - aim|^2 gives the mass m + k h^2 and the prediction
  // (m x~ + k h^2 aim) / (m + k h^2), so the direct chain solve sees the hand as it is.
  handStiffness = 4000;       // N/m
  handMaxForce = 600;         // N
  handF = 0;                  // hand force of the last substep (N)
  private handFrom = [0, 0, 0];
  private handAim = [0, 0, 0];
  extraMass = new Map<number, number>();   // weights hanging on nodes (kg)
  substeps = 24;
  iterations = 3;
  groundFriction = 0.6;
  boxNode = -1;               // the node a weight's box hangs on (Chain.hang), -1: none
  boxClear: Uint8Array;       // per node: has been above the box (Chain.ground)
  // The side a break goes to. The release of the stored strain energy along the rope (the recoil
  // of the two pieces) is the chain's own physics. Sideways a line has nothing: a rope hanging
  // straight down falls straight down after a break, and its pieces stand on the weight as
  // perfect columns, unstable (the knot is a pin) but with nothing to tip them. In a real rope
  // the fibres on one side of the section go first, and the ends part to that side; which side
  // is not known to a line, so it is set per segment (golden angle along the rope,
  // reproducible), and the size is only a seed: equal and opposite impulses on the two ends
  // (momentum kept), each moving a rope node by breakSeed (m/s). The rest (recoil, fall,
  // bending, contacts) is the chain's.
  breakSeed = 0.05;
  private kickNext: number[] = [];
  // A real rope relaxes within the transit time of its stress wave after a break, 1-2 ms over
  // a few metres: it breaks in one place. The chain's node masses are scaled up with the tension
  // for a stable solve (scaleMasses), and its wave is ~25x slower: a fast-loaded rope (the
  // four-rope scene's weight rising ~1 t/s) kept loading at its other end for 7-15 ms and broke
  // there too, two segments in one frame. For BREAK_HOLD after a break nothing else breaks.
  breakHold = 0;
  // Other weights' boxes this rope must keep out of (other ropes in the scene), set every frame:
  // centre x, y, z and half the side, 4 numbers per box.
  obstacles: number[] = [];
  // Fixed solids the rope keeps out of (CPU only; the bungee's bridge, bungeeSim.ts), called with
  // the other contacts.
  solids: ((x: Float64Array, p: Float64Array, w: Float64Array) => void) | null = null;
  // Centre distance (m) two parts of the rope keep from each other, 0: they pass through each
  // other. The rope's diameter; a preview that draws the rope thicker sets the drawn one.
  selfGap: number;
  private pairs = new Int32Array(512); private nPairs = 0;   // segment pairs near each other
  selfD: Float64Array;                               // node corrections of one pass
  // Damping (placeholder for the rope hysteresis of the learned model):
  //  * Kelvin-Voigt time constant (s), capped per segment at critical damping, so it mostly
  //    calms the short stretch waves between neighbouring nodes;
  //  * velocity drag (1/s) for the slow modes: a weight bouncing at ~1 Hz gets a damping
  //    ratio of ~drag / (2 w) ~ 2.5 %, the order of nylon's ~10 % energy loss per cycle.
  tau = 0.02;
  drag = 0.3;
  radius: number;
  nodeR: Float64Array;        // contact radius per node (rope radius, or the size of a weight)
  bars: Bar[] = [];

  // Segment geometry. A straight segment is its chord. A segment whose chord would cut through a
  // bar is wrapped round it: its length is the shortest path from node k round the bar to node
  // k+1 (tangent line, arc at rope-centre radius, tangent line; helical along the bar), so a bar
  // thinner than a segment holds the rope without node contacts and without pushing the segment
  // out, whose sudden lengthening snapped steel ropes at first touch (open item 15). At the onset
  // the arc is 0 and the length equals the chord, so the constraint changes smoothly.
  // nrm / nrmB: unit directions of the path at node k (from k) and at node k+1 (into k+1), the
  // constraint gradients; equal to the chord direction for a straight segment.
  // wrapSide: 0 straight, +-1 the sense the path runs round wrapBar (fixed while it is wrapped,
  // so a segment pulled round the bar past 180 deg does not flip to the other side).
  private nrmB: Float64Array;
  wrapSide: Int8Array; wrapBar: Int16Array;
  wrapAng: Float64Array;      // arc angle of each wrapped segment round its bar (rad)
  wrapPhi: Float64Array;      // angle between its nodes round the bar (continued per substep)
  segLen: Float64Array;
  private nrm: Float64Array; private lam: Float64Array;
  private a: Float64Array; private b: Float64Array; private c: Float64Array; private r: Float64Array;
  private active: Uint8Array;
  private gam: Float64Array;
  private kSec: Float64Array;   // learned law: secant stiffness from the last evaluation (N/m)
  private k0: Float64Array;     // its floor: first-loading secant at a small strain
  private fMax: Float64Array;   // force at the largest strain so far
  // per-segment cached learned law (network runs only when the loading history changes)
  laws: { force(eps: number, em: number, er: number, dir: number, commit?: boolean): number }[] | null = null;
  useLawCache = true;
  private B: Float64Array; private R: Float64Array; private CP: Float64Array;

  // Bending (learned materials, mat.bendM): at each interior node the offset of the node from the
  // point on its neighbours' chord that splits it in the ratio of the segment lengths,
  //   C = x_i - (a x_{i-1} + b x_{i+1}),  a = l2 / (l1 + l2), b = l1 / (l1 + l2),
  // is zero for any straight line (unequal segments too, so no axial force) and |C| =
  // 2 sin(theta / 2) l1 l2 / (l1 + l2) for a turning angle theta. A vector XPBD constraint on C
  // with energy (1/2) k_theta (2 sin(theta / 2))^2 ~ (1/2) (EI / lbar) theta^2, EI the secant of
  // the moment table at the node's curvature theta / lbar (lbar: mean rest length). The nodes split
  // in three colours (i mod 3) so that no two nodes of a colour share a neighbour: Gauss-Seidel
  // here and parallel on the GPU give the same result. Run before the length solve in every
  // iteration, so the lengths are met last (a steel rope reads a 0.1 mm length error as kN). A
  // node next to a wrapped segment has no bending term (the bend is inside the segment's arc).
  bendOn: boolean;
  // bending passes before each length solve: Gauss-Seidel bending converges slowly along the
  // chain; a clamped steel cantilever (tools/cantilever_test.ts) sagged 1.5-1.9x the beam answer
  // at 3 iterations x 1 pass, within 1-10 % of 20 iterations at 3 x 4
  bendSweeps = 4;
  private lamB: Float64Array;
  private lamCap: Float64Array;   // largest (pushing) length multiplier, see solve()
  private pushOnly: Uint8Array;   // a shortened segment: pushes only, see solve()
  unbuckleSpeed = 0.1;            // m/s
  private fA: Float64Array; private fB: Float64Array;   // capstan scaling of a row, see solve()
  // Capstan friction at the nodes on a bar, see contacts(): per node 0 = no friction contact,
  // 2 = stuck, +1 / -1 = sliding towards the higher / lower node indices
  cState: Int8Array;
  private cQ: Float64Array;       // tension ratio across a sliding node (1: none)
  private cBar: Int32Array;       // the bar a node rests on (-1: none, e.g. the end of an arc)
  private tT: Float64Array;       // slip direction of a stuck node (zero vector for the others)
  private cMphi: Float64Array;    // mu phi of a node on a bar (0: none), contacts()
  private cU: Float64Array;       // its slip speed in the last substep
  private lenTmp: Float64Array; private up: Float64Array; private rel: Uint8Array;   // see solve()
  private vSlip: Float64Array;    // node velocities at the end of the last substep
  capstanSlip = 1e-3;             // m/s: a node arriving on a bar faster than this slides

  constructor(public mat: RopeMaterial, points: number[][], seed = 1) {
    this.n = points.length;
    const n = this.n, m = n - 1;
    this.x = new Float64Array(3 * n); this.p = new Float64Array(3 * n); this.v = new Float64Array(3 * n);
    points.forEach((q, i) => this.x.set(q, 3 * i));
    this.L0 = new Float64Array(m);
    for (let k = 0; k < m; k++) this.L0[k] = this.dist(k, k + 1);
    this.mass = new Float64Array(n); this.w = new Float64Array(n); this.pinned = new Uint8Array(n);
    this.broken = new Uint8Array(m); this.tension = new Float64Array(m);
    this.epsMax = new Float64Array(m); this.epsSet = new Float64Array(m); this.over = new Uint8Array(m);
    this.dir = new Int8Array(m).fill(1); this.epsRev = new Float64Array(m); this.epsExt = new Float64Array(m); this.epsF = new Float64Array(m);
    this.rate = new Float64Array(m); this.creep = new Float64Array(m);
    this.rateFactor = new Float64Array(m).fill(1); this.tExt = new Float64Array(m);
    this.legE0 = new Float64Array(m); this.legT0 = new Float64Array(m);
    this.nrm = new Float64Array(3 * m); this.lam = new Float64Array(m);
    this.nrmB = new Float64Array(3 * m); this.segLen = new Float64Array(m);
    this.wrapSide = new Int8Array(m); this.wrapBar = new Int16Array(m); this.wrapAng = new Float64Array(m);
    this.wrapPhi = new Float64Array(m);
    this.a = new Float64Array(m); this.b = new Float64Array(m); this.c = new Float64Array(m); this.r = new Float64Array(m);
    this.active = new Uint8Array(m);
    this.gam = new Float64Array(m); this.kSec = new Float64Array(m);
    this.k0 = new Float64Array(m); this.fMax = new Float64Array(m);
    if (mat.segmentLaw) this.laws = Array.from({ length: m }, () => mat.segmentLaw!());
    if (mat.branch) {
      const k1 = stiffnessFloor(mat);
      for (let k = 0; k < m; k++) { this.k0[k] = k1 / this.L0[k]; this.kSec[k] = this.k0[k]; }
    }
    this.B = new Float64Array(m); this.R = new Float64Array(m); this.CP = new Float64Array(m);
    this.bendOn = !!mat.bendM; this.lamB = new Float64Array(3 * n); this.lamCap = new Float64Array(m);
    this.pushOnly = new Uint8Array(m);
    this.fA = new Float64Array(m).fill(1); this.fB = new Float64Array(m).fill(1);
    this.cState = new Int8Array(n); this.cQ = new Float64Array(n).fill(1);
    this.cBar = new Int32Array(n).fill(-1); this.tT = new Float64Array(3 * n);
    this.cMphi = new Float64Array(n); this.cU = new Float64Array(n);
    this.lenTmp = new Float64Array(m); this.up = new Float64Array(m); this.rel = new Uint8Array(m); this.vSlip = new Float64Array(3 * n);
    for (let k = 0; k < m; k++) this.segLen[k] = this.L0[k];
    this.radius = mat.diameter / 2;
    this.selfGap = mat.diameter; this.selfD = new Float64Array(3 * n);
    this.nodeR = new Float64Array(n).fill(this.radius);
    this.boxClear = new Uint8Array(n);
    // weakest link: segment strengths Weibull(scale s, shape M), scaled so that the expected
    // minimum over the rope is the datasheet break load
    const M = mat.weibullM, rnd = mulberry32(seed);
    const scale = mat.mbl * Math.pow(m, 1 / M) / gamma(1 + 1 / M);
    this.strength = new Float64Array(m);
    for (let k = 0; k < m; k++) this.strength[k] = scale * Math.pow(-Math.log(1 - rnd()), 1 / M);
    this.bendFactor = new Float64Array(m).fill(1);
    this.barAt = new Int16Array(n); this.ang = new Float64Array(n);
    this.updateMasses();
  }

  dist(i: number, j: number) {
    const x = this.x;
    return Math.hypot(x[3 * j] - x[3 * i], x[3 * j + 1] - x[3 * i + 1], x[3 * j + 2] - x[3 * i + 2]);
  }

  updateMasses() {
    const { n, L0, mat } = this;
    for (let i = 0; i < n; i++) {
      const left = i > 0 ? L0[i - 1] : 0, right = i < n - 1 ? L0[i] : 0;
      this.mass[i] = mat.mu * (left + right) / 2 + (this.extraMass.get(i) ?? 0);
      this.w[i] = this.pinned[i] ? 0 : 1 / this.mass[i];
    }
  }

  // Tension-dependent inertia scaling. The length constraints are implicit along each segment,
  // but sideways a taut chain of light nodes is only as stable as an explicit string: a kink
  // travels at sqrt(T / mu) and must cover less than one segment per substep, else the rope
  // zig-zags and over-stretches (seen as soon as a heavy weight pulls at an angle). So each
  // node's inertia is raised to at least massScale * T / L0 * h^2; gravity still acts on the
  // real mass. Taut ropes then react a little sluggishly sideways, slack ropes are unchanged.
  // The fiber-level reference sim uses the same idea (per-segment mass scaling).
  // The scaled inertia must not follow the tension within an oscillation: a node that is heavy
  // while the rope is taut and light while it is slack gains energy every cycle (seen as a steel
  // rope throwing its weight up and snapping it). So the inertia rises at once, with the
  // momentum kept (which takes energy out), and relaxes only slowly (massRelax seconds).
  massScale = 4;
  massRelax = 0.5;
  private mEff = new Float64Array(0);
  private scaleMasses(h: number) {
    const { n, mass, w, tension, L0, v } = this;
    if (this.mEff.length !== n) this.mEff = Float64Array.from(mass);
    const relax = 1 - Math.exp(-h / this.massRelax);
    for (let i = 0; i < n; i++) {
      if (this.pinned[i]) { w[i] = 0; this.mEff[i] = mass[i]; continue; }
      const tl = i > 0 ? tension[i - 1] / L0[i - 1] : 0;
      const tr = i < n - 1 ? tension[i] / L0[i] : 0;
      const target = Math.max(mass[i], this.massScale * Math.max(tl, tr) * h * h);
      let me = Math.max(this.mEff[i], mass[i]);
      if (target > me) {
        const s = me / target, o = 3 * i;
        v[o] *= s; v[o + 1] *= s; v[o + 2] *= s;
        me = target;
      } else me = Math.max(mass[i], me + (target - me) * relax);
      this.mEff[i] = me;
      w[i] = 1 / me;
    }
  }

  pin(i: number, on = true) { this.pinned[i] = on ? 1 : 0; this.updateMasses(); }
  /** Add a bar along z. Segments whose chord already passes through it (a start shape laid round
   * the bar with segments too long for its curvature) are wrapped at once, with their rest length
   * taken along the wrapped path: else the path's extra length reads as strain at the first step
   * (5 % for 3.25 cm segments round the 6 cm demo bar, past a steel rope's break strain). */
  addBar(b: Bar) {
    this.bars.push(b);
    this.p.set(this.x);
    this.wraps();
    for (let k = 0; k < this.n - 1; k++) {
      if (this.wrapSide[k] === 0) continue;
      const f = this.geom(k) / this.L0[k];
      this.L0[k] *= f; this.k0[k] /= f; this.kSec[k] /= f;
      this.segLen[k] = this.L0[k];
    }
    this.updateMasses();
  }
  // hang a steel block of `kg` on node i (contact radius = half its side)
  hang(i: number, kg: number) {
    if (kg > 0) this.extraMass.set(i, kg); else this.extraMass.delete(i);
    this.nodeR[i] = Math.max(this.radius, kg > 0 ? weightSide(kg) / 2 : 0);
    if (this.nodeR[i] > 1.01 * this.radius) this.boxNode = i;   // same test on the GPU
    else if (this.boxNode === i) this.boxNode = -1;
    this.updateMasses();
  }
  /** Puts the nodes at `points`, at rest (a weight lifted back for another drop). The segments
   *  keep their loading history (set, last reversal, rate); the peak starts again. */
  place(points: number[][]) {
    this.boxClear.fill(0);
    for (let i = 0; i < this.n; i++) for (let a = 0; a < 3; a++) {
      this.x[3 * i + a] = this.p[3 * i + a] = points[i][a];
      this.v[3 * i + a] = 0;
    }
    this.peak = 0;
  }
  /** Cuts a share c of the fibres of segment k (load-weighted, see RopeMaterial.cutEff): its
   *  strength drops to the cut section's break load. One segment is on average stronger than
   *  the whole rope by (m)^(1/M) (weakest link), scaled back as for a bar, so the expected
   *  break at the cut is cutEff(c) x MBL. The axial stiffness is left as it is (one segment of
   *  the rope; at the cut the model gives 3-15 % less force at the same strain). */
  cutSegment(k: number, c: number) {
    const eff = this.mat.cutEff ? this.mat.cutEff(c) : 1;
    const m = this.n - 1;
    this.strength[k] *= eff * Math.pow(1 / m, 1 / this.mat.weibullM);
    this.cutAt = k; this.cutFrac = c;
    return eff;
  }
  cutAt = -1; cutFrac = 0;
  grab(i: number) {
    this.held = i; this.heldTarget = [this.x[3 * i], this.x[3 * i + 1], this.x[3 * i + 2]];
    this.handFrom = [...this.heldTarget]; this.handF = 0; this.letGo = false;
  }
  release() { if (this.held >= 0) this.letGo = true; this.held = -1; this.handF = 0; }
  letGo = false;              // the hand held the rope and has let it go (wrapBend)
  /** Force of the hand on the rope (N). */
  handForce() { return this.held < 0 ? 0 : this.handF; }

  step(dt: number) {
    const S = this.substeps, h = dt / S;
    this.beginStep();
    for (let s = 0; s < S; s++) this.substep(h, s, S);
    this.endStep();
  }
  // The parts of a step, for ropes that go through their substeps together (ropeContacts.ts)
  private hp: number[] | null = null;   // where the hand starts from in this step
  beginStep() { this.hp = this.held >= 0 && !this.pinned[this.held] ? this.handFrom : null; }
  endStep() { if (this.hp) this.handFrom = [...this.heldTarget]; }
  /** Substep s of S, of length h. */
  substep(h: number, s: number, S: number) {
    this.open(h);
    this.selfContacts(h, true); this.applyContacts();
    this.predict(h, s, S);
    for (let it = 0; it < this.iterations; it++) {
      this.relax(h, it);
      this.selfContacts(h); this.applyContacts();   // after the bending, whose moments press a knot's parts together
      this.solve(h, it);
    }
    this.finish(h);
  }
  open(h: number) {
    const { v, w } = this;
    this.time += h;
    this.scaleMasses(h);
    for (const k of this.kickNext) {   // the two ends of a fresh break part sideways
      const a = 2.3999632 * k, J = this.breakSeed * this.mat.mu * this.L0[k];
      for (const [i, sg] of [[k, -1], [k + 1, 1]]) {
        if (w[i] === 0) continue;
        const dv = sg * J / this.mass[i];
        v[3 * i] += dv * Math.cos(a); v[3 * i + 2] += dv * Math.sin(a);
      }
    }
    this.kickNext.length = 0;
    this.startContacts();
  }
  predict(h: number, s: number, S: number) {
    const { n, x, p, v, w, hp } = this;
    for (let i = 0; i < n; i++) {
      const o = 3 * i;
      p[o] = x[o]; p[o + 1] = x[o + 1]; p[o + 2] = x[o + 2];
      if (w[i] === 0) continue;
      v[o + 1] -= G * h * this.mass[i] * w[i];   // gravity acts on the real mass
      x[o] += v[o] * h; x[o + 1] += v[o + 1] * h; x[o + 2] += v[o + 2] * h;
    }
    if (hp) {   // the hand moves along a straight line to the mouse target; spring, capped
      const t = (s + 1) / S, o = 3 * this.held, k = this.handStiffness, aim = this.handAim;
      for (let d = 0; d < 3; d++) aim[d] = hp[d] + (this.heldTarget[d] - hp[d]) * t;
      const dl = Math.hypot(aim[0] - p[o], aim[1] - p[o + 1], aim[2] - p[o + 2]);
      if (k * dl > this.handMaxForce) {   // the rope slides through the hand
        const f = this.handMaxForce / (k * dl);
        for (let d = 0; d < 3; d++) aim[d] = p[o + d] + (aim[d] - p[o + d]) * f;
      }
      const me = 1 / w[this.held], kh = k * h * h;
      for (let d = 0; d < 3; d++) x[o + d] = (me * x[o + d] + kh * aim[d]) / (me + kh);
      w[this.held] = 1 / (me + kh);
    }
    this.lam.fill(0);
    this.lamB.fill(0);
    this.wraps();
    this.findPairs();
  }
  // contacts between the constraint passes, the rope constraints last: projecting contacts
  // after the solve leaves sub-mm length errors that a stiff (steel) rope reads as kN
  relax(h: number, it: number) {
    if (it > 0) this.ground();
    if (this.bendOn) for (let sw = 0; sw < this.bendSweeps; sw++) this.bendSolve(h);
  }
  finish(h: number) {
    const { n, x, p, v, hp } = this;
    for (let i = 0; i < 3 * n; i++) v[i] = (x[i] - p[i]) / h;
    if (hp) {
      const o = 3 * this.held, a = this.handAim;
      this.handF = this.handStiffness * Math.hypot(a[0] - x[o], a[1] - x[o + 1], a[2] - x[o + 2]);
    }
    this.damp(h);
    if (this.bars.length) this.vSlip.set(v);
    for (let k = 0; k < n - 1; k++) this.segLen[k] = this.geom(k);
    this.bend();
    this.updateTension(h);
  }

  // angle from node k to node k+1 round its bar in the wrap's sense, continued from wrapPhi
  private rawPhi(k: number) {
    const x = this.x, o = 3 * k, b = this.bars[this.wrapBar[k]], [V] = barAxes(b);
    const aP = Math.atan2(x[o + V] - b.y, x[o] - b.x), aQ = Math.atan2(x[o + 3 + V] - b.y, x[o + 3] - b.x);
    const ref = this.wrapPhi[k];
    return ref + wrapPi(this.wrapSide[k] * (aQ - aP) - ref);
  }

  // Length of segment k and its path directions (nrm, nrmB, wrapAng): see wrapSide.
  private geom(k: number) {
    const { x, nrm, nrmB } = this;
    const o = 3 * k;
    const s = this.wrapSide[k];
    if (s !== 0) {
      const b = this.bars[this.wrapBar[k]], R = b.r + this.radius, [V, A] = barAxes(b);
      const px = x[o] - b.x, py = x[o + V] - b.y, qx = x[o + 3] - b.x, qy = x[o + 3 + V] - b.y;
      // the nodes are kept outside the bar by the node contacts; clamp the remainder
      const dP = Math.max(Math.hypot(px, py), R * (1 + 1e-9)), dQ = Math.max(Math.hypot(qx, qy), R * (1 + 1e-9));
      const aP = Math.atan2(py, px), aQ = Math.atan2(qy, qx);
      // angle from node k to node k+1 round the bar in the wrap's sense, continued from the
      // substep start (wrapPhi): with both nodes on the bar it closes to 0 when the segment
      // leaves it, and taken modulo 2 pi it would jump to 2 pi there (a full turn of length)
      const ref = this.wrapPhi[k];
      const phi = ref + wrapPi(s * (aQ - aP) - ref);
      const alP = Math.acos(R / dP), alQ = Math.acos(R / dQ);
      const th = phi - alP - alQ;
      if (th > 0) {
        const tP = Math.sqrt(dP * dP - R * R), tQ = Math.sqrt(dQ * dQ - R * R);
        // tangent points; the path directions there are the circle's tangents in the wrap's
        // sense (not (T - P) / tP: a node resting on the bar has tP ~ 0 and that is 0 / 0)
        const gP = aP + s * alP, gQ = aQ - s * alQ;
        const ax = -s * Math.sin(gP), ay = s * Math.cos(gP);
        const bx = -s * Math.sin(gQ), by = s * Math.cos(gQ);
        const Lxy = tP + tQ + R * th, dz = x[o + 3 + A] - x[o + A], L = Math.hypot(Lxy, dz);
        const f = Lxy / L;
        nrm[o] = ax * f; nrm[o + V] = ay * f; nrm[o + A] = dz / L;
        nrmB[o] = bx * f; nrmB[o + V] = by * f; nrmB[o + A] = dz / L;
        this.wrapAng[k] = th;
        return L;
      }
    }
    const dx = x[o + 3] - x[o], dy = x[o + 4] - x[o + 1], dz = x[o + 5] - x[o + 2];
    const len = Math.hypot(dx, dy, dz) || 1e-12;
    nrm[o] = nrmB[o] = dx / len; nrm[o + 1] = nrmB[o + 1] = dy / len; nrm[o + 2] = nrmB[o + 2] = dz / len;
    this.wrapAng[k] = 0;
    return len;
  }

  // Start and end wraps, once per substep after the prediction. A straight segment wraps when its
  // chord now passes closer to a bar's axis than bar + rope radius, or has crossed the axis since
  // the substep start; the sense is the side the bar was on at the start. A wrapped segment
  // straightens when its arc closes (geom gives no arc).
  private wraps() {
    const { x, p, wrapSide, wrapBar, broken } = this;
    const m = this.n - 1;
    for (let k = 0; k < m; k++) {
      if (broken[k]) { wrapSide[k] = 0; continue; }
      if (wrapSide[k] !== 0) {
        this.wrapPhi[k] = this.rawPhi(k);
        this.geom(k);
        if (this.wrapAng[k] <= 0) wrapSide[k] = 0;
        continue;
      }
      const o = 3 * k;
      for (let j = 0; j < this.bars.length; j++) {
        const b = this.bars[j], R = b.r + this.radius, [V, A] = barAxes(b);
        const zm = 0.5 * (x[o + A] + x[o + 3 + A]);
        if (zm < b.z0 || zm > b.z1) continue;
        // chord now: closest point to the axis (in the bar's plane)
        const ax = x[o] - b.x, ay = x[o + V] - b.y, ex = x[o + 3] - x[o], ey = x[o + 3 + V] - x[o + V];
        const ee = ex * ex + ey * ey;
        if (ee < 1e-18) continue;
        const t = -(ax * ex + ay * ey) / ee;
        if (t <= 0 || t >= 1) continue;
        const crossNow = ex * -ay - ey * -ax;   // (Q - P) x (O - P), z
        const ox = p[o] - b.x, oy = p[o + V] - b.y, fx = p[o + 3] - p[o], fy = p[o + 3 + V] - p[o + V];
        const crossOld = fx * -oy - fy * -ox;
        const dist = Math.abs(crossNow) / Math.sqrt(ee);
        if (dist >= R && crossNow * crossOld >= 0) continue;
        const side = crossOld !== 0 ? crossOld : crossNow;
        wrapSide[k] = side < 0 ? -1 : 1; wrapBar[k] = j;
        // at the onset the arc is short: the angle between the nodes lies in [0, 2 pi)
        this.wrapPhi[k] = 0;
        const phi0 = this.rawPhi(k);
        this.wrapPhi[k] = phi0 - 2 * Math.PI * Math.floor(phi0 / (2 * Math.PI));
        // A chord that sweeps over the axis starts a wrap of at most a little over half a turn.
        // Near a full turn means the nodes almost coincide (a segment buckled to 0.3 mm next to
        // a pole "crossed" it): that wrap read 10x the segment's length, the solver pulled its
        // nodes apart round the pole and a steel rope held in the middle broke at MN.
        if (this.wrapPhi[k] > 1.5 * Math.PI) { wrapSide[k] = 0; continue; }
        this.geom(k);
        if (this.wrapAng[k] <= 0) wrapSide[k] = 0; else break;
      }
    }
  }

  // Share of the bending stiffness kept at a node next to a wrapped segment: all of it while the
  // segment turns by less than WRAP_BEND[0] round its bar, none past WRAP_BEND[1] (its chord says
  // nothing about the bend there). With no bending at all next to a wrapped segment a slack rope
  // folded by 60-70 deg where it left a pole; when that segment unwrapped the full stiffness came
  // back at once and flung the node at 1-3 m/s, over and over: a slack coil trembled for ever.
  // Only while slack (T below Tc = EI / R^2, what it takes to bend the rope onto the bar), and only
  // for ropes soft enough to lie on the bar (WRAP_EI; nylon 0.0015, polyester 0.018 N m^2). A steel
  // rope (0.34) fought the bar contact: thrown off a 2 cm bar (40-100 kN, wrong break point), stuck
  // on a 3 cm one where friction lets it slide, 44 kN in a coil put round a 10 cm pole. It has its
  // bending there only once the hand has let it go, with no weight on it (letGo) and hardly any
  // tension (WRAP_STIFF_T): without, a coil of 1.5 turns let go never came to rest (50-70 mm/s on
  // average); by the tension alone, a rope laid tight round a bar threw itself off before its
  // weight came on (100 kN).
  private EI0 = 0;
  private wrapBend(k: number) {
    if (this.wrapSide[k] === 0) return 1;
    if (this.EI0 > WRAP_EI && !(this.letGo && this.boxNode < 0)) return 0;
    const R = this.bars[this.wrapBar[k]].r + this.radius, T = this.tension[k];
    const Tc = this.EI0 > WRAP_EI ? WRAP_STIFF_T : this.EI0 / (R * R);
    return Math.min(1, Math.max(0, (WRAP_BEND[1] - this.wrapPhi[k]) / (WRAP_BEND[1] - WRAP_BEND[0])))
      * (T > Tc ? (Tc / T) ** 2 : 1);
  }

  /** Bending constraints, one pass over the three node colours (see bendOn). */
  private bendSolve(h: number) {
    const { x, w, L0, broken, wrapSide, lamB } = this;
    const tab = this.mat.bendM!, d = this.mat.diameter, n = this.n;
    const kd1 = tab.kdMax / (tab.M.length - 1) ** 2, EI0 = tab.M[1] / (kd1 / d);   // first interval
    this.EI0 = EI0;
    for (let col = 0; col < 3; col++) {
      for (let i = 1 + col; i < n - 1; i += 3) {
        if (broken[i - 1] || broken[i]) continue;
        const onBar = this.wrapBend(i - 1) * this.wrapBend(i);
        if (onBar === 0) continue;
        const o = 3 * i;
        const e1x = x[o] - x[o - 3], e1y = x[o + 1] - x[o - 2], e1z = x[o + 2] - x[o - 1];
        const e2x = x[o + 3] - x[o], e2y = x[o + 4] - x[o + 1], e2z = x[o + 5] - x[o + 2];
        const l1 = Math.hypot(e1x, e1y, e1z), l2 = Math.hypot(e2x, e2y, e2z);
        if (l1 < 1e-9 || l2 < 1e-9) continue;
        const a = l2 / (l1 + l2), b = l1 / (l1 + l2);
        const weff = w[i] + a * a * w[i - 1] + b * b * w[i + 1];
        if (weff === 0) continue;
        // turning angle, curvature, secant stiffness of the moment table
        const cx = e1y * e2z - e1z * e2y, cy = e1z * e2x - e1x * e2z, cz = e1x * e2y - e1y * e2x;
        const th = Math.atan2(Math.hypot(cx, cy, cz), e1x * e2x + e1y * e2y + e1z * e2z);
        const lbar = 0.5 * (L0[i - 1] + L0[i]), kap = th / lbar;
        const EI = kap * d > kd1 ? bendMoment(tab, kap * d) / kap : EI0;
        // theta ~ c |C| with c = (l1 + l2) / (l1 l2), taken at the rest lengths: at the current
        // ones the stiffness grows as 1 / l^2 when a slack segment shortens, and a steel rope
        // rebounding after a catch collapsed its segments to zero length (636 kN)
        const c = (L0[i - 1] + L0[i]) / (L0[i - 1] * L0[i]);
        const K = onBar * EI / lbar * c * c;
        if (!(K > 0)) continue;
        const al = 1 / (K * h * h);
        // the force on each node is along C (momentum and angular momentum kept); C has a
        // component along the segments of order theta^2, which the length solve must resist
        // in compression too (see lamCap)
        for (let dd = 0; dd < 3; dd++) {
          const C = a * (x[o + dd] - x[o - 3 + dd]) - b * (x[o + 3 + dd] - x[o + dd]);
          const dl = (-C - al * lamB[o + dd]) / (weff + al);
          lamB[o + dd] += dl;
          x[o + dd] += w[i] * dl;
          x[o - 3 + dd] -= a * w[i - 1] * dl;
          x[o + 3 + dd] -= b * w[i + 1] * dl;
        }
        this.foldStop(i);
      }
    }
  }

  // No hairpin at one node: the two neighbours of node i stay FOLD_GAP rope diameters apart, or
  // FOLD_GAP_SEG segment lengths if that is less (a turn of up to ~143 deg stays free). In
  // diameters alone the rule tightened with the segment length: 1 cm segments of 6 mm nylon could
  // turn only 106 deg, small loops of a slack rope locked instead of opening when it went taut, and
  // a caught weight lost most of its rebound (6 % of the energy back instead of 35 %). Near 180 deg the bending
  // correction points along the segments, so it cannot open a fold, and a slack shock cord
  // lifted off the ground lay folded flat onto itself at one node (open item 16). A hard,
  // one-sided projection along the neighbours' separation (in the ground plane, across the
  // rope, when they coincide). Ordinary bends never reach it.
  private foldStop(i: number) {
    const { x, w } = this;
    const dMin = Math.min(FOLD_GAP * this.mat.diameter, FOLD_GAP_SEG * 0.5 * (this.L0[i - 1] + this.L0[i]));
    const o0 = 3 * (i - 1), o1 = 3 * (i + 1);
    let nx = x[o1] - x[o0], ny = x[o1 + 1] - x[o0 + 1], nz = x[o1 + 2] - x[o0 + 2];
    const dist = Math.hypot(nx, ny, nz);
    if (dist >= dMin) return;
    const ws = w[i - 1] + w[i + 1];
    if (ws === 0) return;
    if (dist > 1e-6 * dMin) { nx /= dist; ny /= dist; nz /= dist; }
    else {
      // coincident: across the segment into node i, horizontal (e x up)
      const ex = x[3 * i] - x[o0], ez = x[3 * i + 2] - x[o0 + 2];
      const el = Math.hypot(ex, ez);
      if (el < 1e-12) { nx = 1; ny = 0; nz = 0; } else { nx = -ez / el; ny = 0; nz = ex / el; }
    }
    const corr = dMin - dist;
    const s0 = corr * w[i - 1] / ws, s1 = corr * w[i + 1] / ws;
    x[o0] -= nx * s0; x[o0 + 1] -= ny * s0; x[o0 + 2] -= nz * s0;
    x[o1] += nx * s1; x[o1 + 1] += ny * s1; x[o1 + 2] += nz * s1;
  }

  solve(h: number, it = 0) {
    const { x, p, w, L0, nrm, nrmB, a, b, c, r, active, lam, mat, B, R, CP } = this;
    const m = this.n - 1;
    const gam = this.gam;
    const lens = this.lenTmp, up = this.up, rel = this.rel;
    const tT = this.tT;
    if (it === 0) {   // friction states for this substep, from the directions at its start
      for (let k = 0; k < m; k++) this.geom(k);
      this.contacts();
    }
    // a stuck node does not move in its slip direction (the prediction and the bending passes may
    // have moved it); directions from the last path directions
    this.slipDirs();
    for (let i = 1; i < this.n - 1; i++) {
      if (this.cState[i] !== 2) continue;
      const o = 3 * i;
      const s = (x[o] - p[o]) * tT[o] + (x[o + 1] - p[o + 1]) * tT[o + 1] + (x[o + 2] - p[o + 2]) * tT[o + 2];
      x[o] -= s * tT[o]; x[o + 1] -= s * tT[o + 1]; x[o + 2] -= s * tT[o + 2];
    }
    for (let k = 0; k < m; k++) lens[k] = this.geom(k);
    this.slipDirs();
    // a stuck node's inverse mass in the solve is w (1 - t t^T), t its slip direction (zero vector
    // for the others): pA / pB, the projections of row k's directions at its two nodes on t
    const pA = (k: number) => { const o = 3 * k; return nrm[o] * tT[o] + nrm[o + 1] * tT[o + 1] + nrm[o + 2] * tT[o + 2]; };
    const pB = (k: number) => { const o = 3 * k, q = o + 3; return nrmB[o] * tT[q] + nrmB[o + 1] * tT[q + 1] + nrmB[o + 2] * tT[q + 2]; };
    for (let k = 0; k < m; k++) {
      const o = 3 * k;
      const len = lens[k];
      const es = this.epsSet[k] + this.creep[k];
      const d = len / L0[k] - 1 - es;   // strain beyond the permanent set and the creep
      // XPBD multiplier is negative in tension (dC/dx of the far node points along +n).
      // Nearly taut segments start in the active set: taking only the stretched ones lets the
      // correction travel one segment per iteration down a falling rope (spurious stretch
      // waves); segments the solve would push apart are dropped by the active-set loop below.
      active[k] = !this.broken[k] && (d > -1e-3 || lam[k] < 0 || this.bendOn) ? 1 : 0;
      B[k] = 1; R[k] = 0; gam[k] = 0;
      const fA = this.fA, fB = this.fB;
      fA[k] = 1; fB[k] = 1;
      if (this.broken[k] || (!active[k] && mat.branch)) continue;   // slack: rows unused
      // A sliding node on a bar (contacts()): the pull of the row on the side the rope slides
      // towards is cQ times the other's, the bar takes the difference. The ratio is split over
      // the node's two rows: row k pulls its first node with fA lam, its second with fB lam.
      fA[k] = 1 / Math.sqrt(this.cQ[k]); fB[k] = Math.sqrt(this.cQ[k + 1]);
      // secant stiffness about the set length (N/m), at least the small-strain one.
      // A learned law is costly to evaluate (~10 us per call in JS): its secant stiffness comes
      // from the evaluation at the end of the previous substep (updateTension).
      // The secant must be that of the current strain (each iteration), not of the previous
      // substep: on a stiffening curve (steel) a lagged secant pulls too little while the
      // segment stretches and too much while it shortens, so every oscillation gains energy
      // (1000 kg on steel grew from rest to 2.4..18 kN in 5 s). With the per-segment tables
      // (useLawCache) a learned law costs a table lookup here.
      let kk = this.kSec[k];
      const dd = Math.max(d, 1e-4);
      if (!mat.branch) kk = Math.max(this.segTension(k, this.epsSet[k] + dd) / (dd * L0[k]), 1e-6);
      else if (this.laws && this.useLawCache) kk = Math.max(this.segTension(k, this.epsSet[k] + dd, false) / (dd * L0[k]), this.k0[k]);
      const alpha = 1 / (kk * h * h);
      // Kelvin-Voigt damping (XPBD damping term), viscous force = k * tau * stretch rate, with
      // tau capped at the segment's own critical value: a fixed tau over-damps the stiff
      // segment-scale modes of light segments, which then creep (delayed, spurious stretch)
      const tauK = Math.min(this.tau, 1 / Math.sqrt(kk * (w[k] + w[k + 1] + 1e-12)));
      const g = (gam[k] = tauK / h);
      const rate = nrmB[o] * (x[o + 3] - p[o + 3]) + nrmB[o + 1] * (x[o + 4] - p[o + 4]) + nrmB[o + 2] * (x[o + 5] - p[o + 5])
        - nrm[o] * (x[o] - p[o]) - nrm[o + 1] * (x[o + 1] - p[o + 1]) - nrm[o + 2] * (x[o + 2] - p[o + 2]);
      const ea = pA(k), eb = pB(k);
      B[k] = (1 + g) * (w[k] * fA[k] * (1 - ea * ea) + w[k + 1] * fB[k] * (1 - eb * eb)) + alpha;
      // A segment shorter than its rest length (bendOn: it is in the active set) only pushes, and
      // only back towards its length at the substep start plus unbuckleSpeed h: restoring a
      // buckled segment in one substep kicked its light nodes at ~20 m/s (steel drop rebound:
      // segments collapsed, 650 kN); left slack, slow drifts collapsed segments to zero length
      // (a steel rope lifted off the ground turned at one node).
      let target = L0[k] * (1 + es);
      // 2: shorter than half its length, no Euler cap (it must not pass through zero length: the
      // segment then points backwards, a 180 deg fold the bending term cannot open, a shock cord
      // recoiling on the ground kept a Z fold)
      this.pushOnly[k] = this.bendOn && d < -1e-3 && this.wrapSide[k] === 0 ? (d < -0.5 ? 2 : 1) : 0;
      // on a bar too, for the ropes that keep their bending there (wrapBend)
      if (this.bendOn && d < -1e-3 && (this.wrapSide[k] === 0 || this.EI0 <= WRAP_EI)) target = Math.min(target, this.segLen[k] + this.unbuckleSpeed * h);
      up[k] = L0[k] * (1 + es) - target;
      R[k] = -(len - target) - alpha * lam[k] - g * rate;
    }
    // coupling of rows k and k+1 through node k+1 (row k is scaled by its own 1 + gamma)
    for (let k = 0; k + 1 < m; k++) {
      CP[k] = this.broken[k] || this.broken[k + 1] ? 0
        : -w[k + 1] * (nrmB[3 * k] * nrm[3 * k + 3] + nrmB[3 * k + 1] * nrm[3 * k + 4] + nrmB[3 * k + 2] * nrm[3 * k + 5]
          - pB(k) * pA(k + 1));
    }
    // Active-set loop: inactive rows release their multiplier (dl = -lam, i.e. lam -> 0) and
    // act on their neighbours through the shared node; a row whose solution would push
    // (lam > 0) is made inactive and the chain solved again. Clamping afterwards instead leaves
    // the neighbours with corrections computed for a push that never happens, which over-
    // stretches segments in fast events such as the snap-back after a break.
    // With bending (bendOn) a nearly taut segment (in the active set) also resists shortening,
    // up to its Euler load pi^2 EI / L0^2: past that it buckles and is released like a slack one
    // (lam -> 0). Without it the bending correction slid a node along a segment that had no
    // compression stiffness, and a clamped steel cantilever folded at its first free node (that
    // segment shortened by 98 %). Holding a released row at the cap instead (a buckled segment
    // carrying its Euler load) kicked the light node next to a heavy one by ~0.5 m in a substep
    // (steel drop: segments collapsed, 600 kN), and so did making slack segments active.
    const cap = this.lamCap;
    if (this.bendOn) {
      const tab = mat.bendM!, kd1 = tab.kdMax / (tab.M.length - 1) ** 2;
      const pe = Math.PI * Math.PI * tab.M[1] / (kd1 / mat.diameter) * h * h;
      for (let k = 0; k < m; k++) cap[k] = this.pushOnly[k] === 2 ? Infinity : pe / (L0[k] * L0[k]);
    }
    // A shortened row (pushOnly) released because it would pull comes back if the others stretch it
    // past its rest length after all, pulling from there. Left out, a segment 1 % short in a slack
    // rope going taut ended the substep 3-100 % long with no tension; the error ran along the rope,
    // flung its nodes at up to 100 m/s and a steel coil pulled tight round a pole broke at MN.
    rel.fill(0);
    for (let pass = 0; pass < ACTIVE_PASSES; pass++) {
      for (let k = 0; k < m; k++) {
        if (active[k]) {
          b[k] = B[k]; r[k] = R[k];
          // (row k-1's force at node k is scaled by its fB, row k+1's by its fA)
          a[k] = k > 0 ? (1 + gam[k]) * this.fB[k - 1] * CP[k - 1] : 0;
          c[k] = k + 1 < m ? (1 + gam[k]) * this.fA[k + 1] * CP[k] : 0;
        } else { b[k] = 1; r[k] = -lam[k]; a[k] = 0; c[k] = 0; }
      }
      // Thomas algorithm (in place: c -> c', r -> solution)
      c[0] = c[0] / b[0]; r[0] = r[0] / b[0];
      for (let k = 1; k < m; k++) {
        const den = b[k] - a[k] * c[k - 1];
        c[k] = c[k] / den;
        r[k] = (r[k] - a[k] * r[k - 1]) / den;
      }
      for (let k = m - 2; k >= 0; k--) r[k] -= c[k] * r[k + 1];
      // Rows not stretched are released first: a stretched row can come out pushing only through
      // a pushing neighbour, and once released it never came back (two wrapped segments on a
      // pole, one 13 % short, the other 12 % long and left slack for several substeps; it then
      // snapped back, flung its nodes at 15 m/s and a polyester coil read 4.3 kN at rest)
      let changed = false;
      for (let pri = 0; pri < 2 && !changed; pri++) {
        for (let k = 0; k < m; k++) {
          if (!active[k] || !(lam[k] + r[k] > cap[k] || (this.pushOnly[k] && lam[k] + r[k] < 0))) continue;
          if (pri === 0 && lens[k] / L0[k] - 1 - this.epsSet[k] - this.creep[k] > 0) continue;
          if (rel[k] === 2) continue;
          active[k] = 0; rel[k] = 1; changed = true;
        }
      }
      if (!changed) {
        for (let k = 0; k < m; k++) {
          if (rel[k] !== 1 || !this.pushOnly[k]) continue;
          const need = R[k] + up[k] - (k > 0 ? (1 + gam[k]) * this.fB[k - 1] * CP[k - 1] * r[k - 1] : 0)
            - (k + 1 < m ? (1 + gam[k]) * this.fA[k + 1] * CP[k] * r[k + 1] : 0);
          if (lam[k] + need / B[k] >= 0) continue;
          active[k] = 1; rel[k] = 2; this.pushOnly[k] = 0; R[k] += up[k]; changed = true;
        }
      }
      if (!changed) break;
    }
    for (let k = 0; k < m; k++) {
      let dl = r[k];
      // only if the loop ran out of passes
      if (lam[k] + dl > cap[k] || (this.pushOnly[k] && lam[k] + dl < 0)) dl = -lam[k];
      if (dl === 0) continue;
      lam[k] += dl;
      const o = 3 * k;
      const fa = this.fA[k], fb = this.fB[k], ea = pA(k), eb = pB(k);
      // (w n) dl, in this order: without bars the result is bit for bit that of the solve
      // before the friction (a slack shock cord is chaotic enough to show 1e-16)
      for (let d = 0; d < 3; d++) {
        x[o + d] -= w[k] * (nrm[o + d] - ea * tT[o + d]) * fa * dl;
        x[o + 3 + d] += w[k + 1] * (nrmB[o + d] - eb * tT[o + 3 + d]) * fb * dl;
      }
    }
  }

  // Capstan friction (Coulomb, stick and slip) at the nodes on a bar. A node's turn phi is its
  // corner (a node resting on a bar) plus half the arc of each wrapped segment next to it; across
  // it the two rows' pulls may differ by up to q = e^(mu phi) (the bar takes the difference).
  //   stuck (2): the node does not move in its slip direction t (on a bar: the bar's surface
  //     tangent; the end of an arc off the bar: the rope's direction). Its inverse mass in the rope
  //     solve is w (1 - t t^T): it still moves across t, onto the bar or with the rope swinging (an
  //     isotropic zero left the ends of an arc over a 1 cm bar falling freely, and a steel rope
  //     broke at 41 kN while its weight was hung on). solve() takes back its motion along t. It
  //     slides once the tensions on its two sides (last substep) differ by more than q.
  //   sliding (+1 / -1, towards the higher / lower indices): the row on the side it slides towards
  //     pulls q times harder (cQ), until its velocity along t stops or turns: stuck again.
  //   a node arriving on the bar slides if it moves faster than capstanSlip, else it sticks.
  // A friction ratio picked from the slip speed instead (ramped over 1 mm/s) is explicit: it
  // reversed the slip it resisted every substep, the rope rattled at half the substep rate and
  // the mean friction vanished (weights 1.1 : 1 on a 3 cm bar, e^(mu theta) 1.87, crept 20 mm/s).
  private contacts() {
    const { x, n, nrm, nrmB, nodeR, cState, cQ, cBar, tT, vSlip, tension, cMphi, cU } = this;
    cQ.fill(1);
    cBar.fill(-1);
    cMphi.fill(0);
    if (this.bars.length === 0) { cState.fill(0); return; }
    cState[0] = 0; cState[n - 1] = 0;
    for (let i = 1; i < n - 1; i++) {
      const o = 3 * i;
      let mphi = 0;   // mu phi
      if (!this.broken[i - 1] && !this.broken[i]) {
        const ax = nrmB[o - 3], ay = nrmB[o - 2], az = nrmB[o - 1], bx = nrm[o], by = nrm[o + 1], bz = nrm[o + 2];
        for (let j = 0; j < this.bars.length; j++) {   // the corner of a node resting on a bar
          const b = this.bars[j], [V, A] = barAxes(b);
          if (b.mu <= 0 || x[o + A] < b.z0 || x[o + A] > b.z1) continue;
          if (Math.hypot(x[o] - b.x, x[o + V] - b.y) > b.r + nodeR[i] + 0.2 * this.radius) continue;
          // the turn round the bar's axis only: a bend along it (a coil sagging down a pole)
          // does not press the rope on the bar (it counted 645 deg for a 525 deg steel coil)
          const [a1, b1] = V === 1 ? [ay, by] : [az, bz];
          mphi += b.mu * Math.abs(Math.atan2(ax * b1 - a1 * bx, ax * bx + a1 * b1));
          cBar[i] = j;
          break;
        }
        for (const k of [i - 1, i]) {   // the arcs
          if (this.wrapSide[k] !== 0 && this.wrapAng[k] > 0) mphi += 0.5 * this.bars[this.wrapBar[k]].mu * this.wrapAng[k];
        }
      }
      if (mphi < 1e-6 || !this.slipDir(i)) mphi = 0;
      cMphi[i] = mphi;
      cU[i] = mphi > 0 ? vSlip[o] * tT[o] + vSlip[o + 1] * tT[o + 1] + vSlip[o + 2] * tT[o + 2] : 0;
    }
    // A run of consecutive nodes on a bar sticks or slides as one (each node on its own chattered:
    // between two stuck nodes a stiff segment's tension jumped, and its neighbours slid against
    // the load, so a steel rope 2.1 : 1 over a 10 cm bar never slid). Across the run the outer
    // tensions may differ by e^(sum mu phi); its slip speed is the nodes' mean.
    for (let i0 = 1; i0 < n - 1; i0++) {
      if (cMphi[i0] === 0) { cState[i0] = 0; continue; }
      let i1 = i0, mphi = 0, u = 0, np = 0, nm = 0, ns = 0;
      for (; i1 < n - 1 && cMphi[i1] > 0; i1++) {
        mphi += cMphi[i1]; u += cU[i1];
        const s = cState[i1];
        if (s === 1) np++; else if (s === -1) nm++; else if (s === 2) ns++;
      }
      u /= i1 - i0;
      // the run's last state: the most common one among its nodes (nodes come and go)
      let st = np + nm + ns === 0 ? 0 : ns >= np && ns >= nm ? 2 : np >= nm ? 1 : -1;
      const q = Math.exp(mphi), Ta = tension[i0 - 1], Tb = tension[i1 - 1];
      if (st === 0) st = Math.abs(u) > this.capstanSlip ? Math.sign(u) : 2;
      else if (st === 2) {
        if (Tb > q * Ta * (1 + 1e-9) + 1e-9) st = 1;
        else if (Ta > q * Tb * (1 + 1e-9) + 1e-9) st = -1;
      } else if (u * st <= 0) st = 2;
      for (let i = i0; i < i1; i++) {
        cState[i] = st;
        if (st !== 2) cQ[i] = Math.exp(cMphi[i] * st);
      }
      // A stuck run also holds inside: its tightest segment may exceed its outer tensions only by
      // the friction on either side of it, else that side slides towards it. The outer check alone
      // let a coil keep a segment stretched between two stuck nodes (steel round a pole: 13.4 kN
      // inside, 0.6 and 0.9 kN outside, a friction ratio of 1.1)
      if (st === 2 && i1 - i0 >= 2) {
        let km = i0, Tm = tension[i0];
        for (let k = i0 + 1; k < i1 - 1; k++) if (tension[k] > Tm) { Tm = tension[k]; km = k; }
        let mL = 0, mR = 0;
        for (let i = i0; i <= km; i++) mL += cMphi[i];
        for (let i = km + 1; i < i1; i++) mR += cMphi[i];
        if (Tm > Math.exp(mL) * Ta * (1 + 1e-9) + 1e-9) for (let i = i0; i <= km; i++) { cState[i] = 1; cQ[i] = Math.exp(cMphi[i]); }
        if (Tm > Math.exp(mR) * Tb * (1 + 1e-9) + 1e-9) for (let i = km + 1; i < i1; i++) { cState[i] = -1; cQ[i] = Math.exp(-cMphi[i]); }
      }
      i0 = i1 - 1;
    }
  }

  // slip direction of node i into tT (unit, towards the higher indices; see contacts()); false
  // (and a zero vector) where it has none
  private slipDir(i: number) {
    const { x, nrm, nrmB, tT } = this, o = 3 * i, j = this.cBar[i];
    let tx: number, ty: number, tz: number, tl: number;
    if (j >= 0) {
      const b = this.bars[j], t3 = [0, 0, 0], [V] = barAxes(b);
      t3[0] = -(x[o + V] - b.y); t3[V] = x[o] - b.x;   // round the bar's axis
      [tx, ty, tz] = t3;
      tl = Math.hypot(tx, ty, tz);
    } else {
      tx = nrmB[o - 3] + nrm[o]; ty = nrmB[o - 2] + nrm[o + 1]; tz = nrmB[o - 1] + nrm[o + 2];
      tl = Math.hypot(tx, ty, tz);
      if (tl < 1e-6) tl = 0;
    }
    if (tl < 1e-12) { tT[o] = tT[o + 1] = tT[o + 2] = 0; return false; }
    const s = tx * (x[o + 3] - x[o - 3]) + ty * (x[o + 4] - x[o - 2]) + tz * (x[o + 5] - x[o - 1]) < 0 ? -1 / tl : 1 / tl;
    tT[o] = tx * s; tT[o + 1] = ty * s; tT[o + 2] = tz * s;
    return true;
  }

  // slip directions of the stuck nodes (zero vector for the others), from the current geometry
  private slipDirs() {
    const tT = this.tT;
    tT.fill(0);
    for (let i = 1; i < this.n - 1; i++) if (this.cState[i] === 2) this.slipDir(i);
  }

  // Contacts with the ground (y = 0) and with horizontal bars along z. Position-based Coulomb
  // friction: the tangential motion of this substep is cut by mu * penetration depth.
  // A weight is a steel cube hanging under its node: the knot sits on its top face (the rope's
  // centre a rope radius above it), so the cube's centre is nodeR (half its side) plus the rope
  // radius below the node (boxDrop). The rest of the rope stays out of it, pushed out through the
  // nearest face, so next to the knot the rope can lie flat on the top but not dip into it; and
  // only once a node has been above the box (boxClear): the slack loop of the drop scenes starts
  // through and under the box, and a falling box would catch it there and hang on it.
  boxDrop(i: number) { return i === this.boxNode ? this.nodeR[i] + this.radius : 0; }
  private ground() {
    const { x, n, w, nodeR, boxClear } = this;
    const mu = this.groundFriction;
    const bi = this.boxNode, bR = bi >= 0 ? nodeR[bi] : 0, bE = bR + this.radius;
    const bx = bi >= 0 ? x[3 * bi] : 0, by = bi >= 0 ? x[3 * bi + 1] - this.boxDrop(bi) : 0, bz = bi >= 0 ? x[3 * bi + 2] : 0;
    for (let i = 0; i < n; i++) {
      const o = 3 * i;
      if (w[i] === 0) continue;
      const bo = this.boxDrop(i);
      const pen = nodeR[i] + bo - x[o + 1];
      if (pen > 0) {
        x[o + 1] = nodeR[i] + bo;
        this.friction(o, 0, 1, 0, pen, mu);
      }
      if (bi >= 0 && i !== bi) {
        const rx = x[o] - bx, ry = x[o + 1] - by, rz = x[o + 2] - bz;
        if (ry > bE) boxClear[i] = 1;
        const px = bE - Math.abs(rx), py = bE - Math.abs(ry), pz = bE - Math.abs(rz);
        if (boxClear[i] && px > 0 && py > 0 && pz > 0) this.pushOut(o, rx, ry, rz, px, py, pz, mu);
      }
      // other ropes' boxes: the rope, and this rope's own box (its extent bR, centre bo below)
      const ob = this.obstacles, e = i === bi ? bR : this.radius;
      for (let j = 0; j + 3 < ob.length; j += 4) {
        const E = ob[j + 3] + e;
        const rx = x[o] - ob[j], ry = x[o + 1] - bo - ob[j + 1], rz = x[o + 2] - ob[j + 2];
        const px = E - Math.abs(rx), py = E - Math.abs(ry), pz = E - Math.abs(rz);
        if (px > 0 && py > 0 && pz > 0) this.pushOut(o, rx, ry, rz, px, py, pz, mu);
      }
      for (const b of this.bars) {
        // in the bar's frame; a block hangs bo under its node (in y: across a bar, along a pole)
        const [V, A] = barAxes(b);
        const za = x[o + A] - (A === 1 ? bo : 0);
        if (za < b.z0 || za > b.z1) continue;
        const dx = x[o] - b.x, dy = x[o + V] - (V === 1 ? bo : 0) - b.y, d = Math.hypot(dx, dy) || 1e-9;
        const pb = b.r + nodeR[i] - d;
        if (pb <= 0) continue;
        const nx = dx / d, ny = dy / d;
        x[o] += nx * pb; x[o + V] += ny * pb;
        if (V === 1) this.friction(o, nx, ny, 0, pb, b.mu); else this.friction(o, nx, 0, ny, pb, b.mu);
      }
    }
    this.solids?.(this.x, this.p, this.w);
  }

  /** Segments this far apart along the rope can touch: a U-turn whose legs are selfGap apart takes
   *  half a circle of rope between them. (Nearer ones: foldStop.) */
  selfSkip() {
    let L = 0;
    for (let k = 0; k < this.n - 1; k++) L += this.L0[k];
    return 1 + Math.max(1, Math.ceil(0.5 * Math.PI * this.selfGap / (L / (this.n - 1))));
  }

  // Segment pairs that may touch in this substep: midpoints nearer than their half lengths, the gap
  // and 1 cm of motion.
  private findPairs() {
    this.nPairs = 0;
    if (this.selfGap <= 0) return;
    const { x, segLen, broken } = this, m = this.n - 1, skip = this.selfSkip(), g = this.selfGap + 0.01;
    for (let i = 0; i + skip < m; i++) {
      if (broken[i]) continue;
      const o = 3 * i, ax = x[o] + x[o + 3], ay = x[o + 1] + x[o + 4], az = x[o + 2] + x[o + 5], la = segLen[i] + 2 * g;
      for (let j = i + skip; j < m; j++) {
        const q = 3 * j, r = la + segLen[j];
        const dx = x[q] + x[q + 3] - ax, dy = x[q + 1] + x[q + 4] - ay, dz = x[q + 2] + x[q + 5] - az;
        if (dx * dx + dy * dy + dz * dz > r * r || broken[j]) continue;
        if (2 * this.nPairs + 2 > this.pairs.length) { const b = new Int32Array(2 * this.pairs.length); b.set(this.pairs); this.pairs = b; }
        this.pairs[2 * this.nPairs] = i; this.pairs[2 * this.nPairs + 1] = j; this.nPairs++;
      }
    }
  }

  // The rope against itself: every two segments (capsules) keep selfGap between their nearest
  // points, with Coulomb friction. All contacts of a pass are taken from the same positions and
  // applied together, SELF_RELAX of each (Jacobi: the GPU chain does the same in parallel, and
  // equal and opposite corrections keep the momentum). As with the boxes (startContacts), only what
  // the substep's motion pushed in is a contact. An overlap the substep starts with is opened
  // before the prediction (open: SELF_OPEN / SELF_BACK), without a velocity: opened as part of the
  // contact it gave the rope energy every substep, and a slack shock cord never came to rest (at
  // 0.2 m/s alone the parts of a tight knot crept through each other). The side is that of the substep start, so
  // two parts that crossed within the substep go back. Two segments wrapped round the same bar lie
  // on its surface, their chords do not: they are compared along the bar where their arcs overlap.
  // Turns that cross each other on a bar are left alone (in a real rope one rides over the other).
  selfContacts(h: number, open = false) {
    const { x, p, selfGap: gap } = this;
    for (let c = 0; c < this.nPairs; c++) {
      const i = this.pairs[2 * c], j = this.pairs[2 * c + 1], a = 3 * i, b = 3 * j;
      if (this.wrapSide[i] !== 0 && this.wrapSide[j] !== 0 && this.wrapBar[i] === this.wrapBar[j]) {
        const B = this.bars[this.wrapBar[i]], [V, A] = barAxes(B);
        // angles round the bar: each segment from its lower to its upper end
        const f = this.wrapSide[i] * this.wrapPhi[i], g = this.wrapSide[j] * this.wrapPhi[j];
        const ai = Math.atan2(x[a + V] - B.y, x[a] - B.x), aj0 = Math.atan2(x[b + V] - B.y, x[b] - B.x);
        const aj = ai + 0.5 * f + wrapPi(aj0 + 0.5 * g - ai - 0.5 * f) - 0.5 * g;
        const lo = Math.max(Math.min(ai, ai + f), Math.min(aj, aj + g)), hi = Math.min(Math.max(ai, ai + f), Math.max(aj, aj + g));
        if (hi <= lo || Math.abs(f) < 1e-6 || Math.abs(g) < 1e-6) continue;
        const at = (q: Float64Array, th: number) => {
          const u = (th - ai) / f, v = (th - aj) / g;
          return (1 - v) * q[b + A] + v * q[b + 3 + A] - (1 - u) * q[a + A] - u * q[a + 3 + A];
        };
        if (at(x, lo) * at(x, hi) < 0) continue;   // crossing
        const mid = 0.5 * (lo + hi);
        const sep0 = at(open ? x : p, mid), sg = sep0 >= 0 ? 1 : -1;
        // no friction: the bar holds them along its surface (contacts())
        push(this, i, this, j, (mid - ai) / f, (mid - aj) / g, 0, A === 1 ? sg : 0, A === 1 ? 0 : sg, sg * at(x, mid), sg * sep0, gap, 0, h, open);
      } else pairContact(this, i, this, j, gap, h, open);
    }
  }
  // what the contacts of a pass add up to (selfD), together
  applyContacts() {
    if (!this.touched) return;
    for (let o = 0; o < 3 * this.n; o++) this.x[o] += this.selfD[o];
    this.selfD.fill(0);
    this.touched = false;
  }
  touched = false;

  // Penetration a substep starts with is removed without a velocity, before the prediction: only
  // what the motion of the substep pushes in is a contact. A weight's box grows with the weight
  // (hang), and a contact is a position correction: the few mm a frame of a rising weight came
  // out as ~5-14 m/s in one substep. A weight on the floor bounced up 1.3 m, a shock cord's,
  // lying there through the ramp, was thrown 36 m and broke the rope at the pin on its way, and
  // the rope lying on a box's top was flung off it and broke next to the knot.
  private startContacts() {
    const { x, w, nodeR, boxClear } = this;
    const bi = this.boxNode;
    if (bi < 0 && this.obstacles.length === 0) return;
    if (bi >= 0 && w[bi] !== 0) x[3 * bi + 1] = Math.max(x[3 * bi + 1], nodeR[bi] + this.boxDrop(bi));
    const bR = bi >= 0 ? nodeR[bi] : 0, bE = bR + this.radius;
    const bx = bi >= 0 ? x[3 * bi] : 0, by = bi >= 0 ? x[3 * bi + 1] - this.boxDrop(bi) : 0, bz = bi >= 0 ? x[3 * bi + 2] : 0;
    const ob = this.obstacles;
    for (let i = 0; i < this.n; i++) {
      const o = 3 * i;
      if (w[i] === 0) continue;
      if (bi >= 0 && i !== bi && boxClear[i]) {
        const rx = x[o] - bx, ry = x[o + 1] - by, rz = x[o + 2] - bz;
        const px = bE - Math.abs(rx), py = bE - Math.abs(ry), pz = bE - Math.abs(rz);
        if (px > 0 && py > 0 && pz > 0) this.pushOut(o, rx, ry, rz, px, py, pz, 0, false);
      }
      const bo = this.boxDrop(i), e = i === bi ? bR : this.radius;
      for (let j = 0; j + 3 < ob.length; j += 4) {
        const E = ob[j + 3] + e;
        const rx = x[o] - ob[j], ry = x[o + 1] - bo - ob[j + 1], rz = x[o + 2] - ob[j + 2];
        const px = E - Math.abs(rx), py = E - Math.abs(ry), pz = E - Math.abs(rz);
        if (px > 0 && py > 0 && pz > 0) this.pushOut(o, rx, ry, rz, px, py, pz, 0, false);
      }
    }
  }

  // out of a box through the face it is least deep behind (r: from the box centre, p: depths)
  private pushOut(o: number, rx: number, ry: number, rz: number, px: number, py: number, pz: number, mu: number, fr = true) {
    const x = this.x;
    if (px < py && px <= pz) { const s = rx >= 0 ? 1 : -1; x[o] += s * px; if (fr) this.friction(o, s, 0, 0, px, mu); }
    else if (pz < py) { const s = rz >= 0 ? 1 : -1; x[o + 2] += s * pz; if (fr) this.friction(o, 0, 0, s, pz, mu); }
    else { const s = ry >= 0 ? 1 : -1; x[o + 1] += s * py; if (fr) this.friction(o, 0, s, 0, py, mu); }
  }

  private friction(o: number, nx: number, ny: number, nz: number, pen: number, mu: number) {
    const { x, p } = this;
    let dx = x[o] - p[o], dy = x[o + 1] - p[o + 1], dz = x[o + 2] - p[o + 2];
    const dn = dx * nx + dy * ny + dz * nz;
    dx -= dn * nx; dy -= dn * ny; dz -= dn * nz;
    const dt = Math.hypot(dx, dy, dz);
    if (dt < 1e-12) return;
    const f = Math.min(1, mu * pen / dt);
    x[o] -= dx * f; x[o + 1] -= dy * f; x[o + 2] -= dz * f;
  }

  // Strength lost where the rope bends over a bar: segment k's strength is multiplied by the
  // material's bend efficiency at the bar's D/d (mat.bendEff), with the loss scaled by the wrap
  // angle of the contact run it belongs to: the turning of the path at the nodes of the run's
  // segments, its two end nodes included (where the rope comes onto and leaves the bar), plus
  // the arcs of segments wrapped round the bar (geom). A segment is on a bar when it is wrapped
  // round it or its nearest point is within half a rope radius of the surface. The rope conforms
  // to the bar, so the bar's diameter, not the discrete curvature of the chain, sets the bend.
  // Only bars count; a sharp free bend at a weight or the hand is not a pin (open item 14).
  private bend() {
    const tab = this.mat.bendEff, bf = this.bendFactor;
    bf.fill(1);
    if (!tab || this.bars.length === 0) return;
    const { x, n, barAt, ang, broken, nrm, nrmB } = this;
    const m = n - 1;
    for (let i = 0; i < n; i++) {
      ang[i] = 0;
      if (i === 0 || i === n - 1 || broken[i - 1] || broken[i]) continue;
      // turning of the path at node i: into it along segment i-1, out of it along segment i
      const a = 3 * (i - 1), b = 3 * i;
      const c = nrmB[a] * nrm[b] + nrmB[a + 1] * nrm[b + 1] + nrmB[a + 2] * nrm[b + 2];
      ang[i] = Math.acos(Math.min(1, Math.max(-1, c)));
    }
    for (let k = 0; k < m; k++) {
      barAt[k] = -1;
      if (broken[k]) continue;
      if (this.wrapSide[k] !== 0 && this.wrapAng[k] > 0) { barAt[k] = this.wrapBar[k]; continue; }
      const oi = 3 * k, oj = oi + 3;
      for (let j = 0; j < this.bars.length; j++) {
        const b = this.bars[j], [V, A] = barAxes(b);
        const zm = 0.5 * (x[oi + A] + x[oj + A]);
        if (zm < b.z0 || zm > b.z1) continue;
        const ax = x[oi] - b.x, ay = x[oi + V] - b.y, ex = x[oj] - x[oi], ey = x[oj + V] - x[oi + V];
        const ee = ex * ex + ey * ey;
        const t = ee > 1e-18 ? Math.min(1, Math.max(0, -(ax * ex + ay * ey) / ee)) : 0;
        if (Math.hypot(ax + t * ex, ay + t * ey) < b.r + 1.5 * this.radius) { barAt[k] = j; break; }
      }
    }
    for (let k0 = 0; k0 < m;) {
      const j = barAt[k0];
      if (j < 0) { k0++; continue; }
      let k1 = k0;
      while (k1 + 1 < m && barAt[k1 + 1] === j) k1++;
      let wrap = 0;
      for (let i = k0; i <= k1 + 1; i++) wrap += ang[i];
      for (let k = k0; k <= k1; k++) wrap += this.wrapAng[k];   // arcs of wrapped segments
      // The efficiency is relative to the straight rope's break load, the expected weakest of
      // all m segments; the few segments on the bar are on average stronger by (m / run)^(1/M)
      // (weakest link), which would let a rope over a bar hold ~25 % more than the reference
      // says. Scaled back so the run's expected break is efficiency x MBL. (A bar with
      // efficiency ~1 then competes with the rest of the rope and lowers the break ~4 %.)
      // With the wrap: a rope that only touches a bar is not weakened.
      const e = bendEfficiency(tab, 2 * this.bars[j].r / this.mat.diameter, wrap);
      const size = Math.pow((k1 - k0 + 1) / m, Math.min(1, wrap / Math.PI) / this.mat.weibullM);
      for (let k = k0; k <= k1; k++) bf[k] = e * size;
      k0 = k1 + 1;
    }
  }

  private damp(h: number) {
    const { v, n } = this;
    const air = Math.exp(-this.drag * h);
    for (let i = 0; i < n; i++) {
      // The drag stands in for the losses of a rope that carries something: a weight feels it only
      // as far as the rope holds it (from half its weight up). In free fall it took 8 % of the
      // energy out of a 0.5 m drop, where the air really takes nothing from a steel block.
      let f = air;
      if (this.nodeR[i] > 1.01 * this.radius) {
        const T = Math.max(i > 0 ? this.tension[i - 1] : 0, i < n - 1 ? this.tension[i] : 0);
        f = Math.exp(-this.drag * h * Math.min(1, 2 * T / (this.mass[i] * G)));
      }
      v[3 * i] *= f; v[3 * i + 1] *= f; v[3 * i + 2] *= f;
    }
    if (!this.bendOn) return;
    // Bending loss (Kelvin-Voigt, moment BEND_LOSS EI d(curvature)/dt), implicit, node by node on
    // the velocities: fibres rub as a rope bends, and without it nothing but the air took the
    // energy out of a kink's flicker. Momentum is kept; long waves and swings hardly feel it.
    const { w, L0, broken } = this, tab = this.mat.bendM!;
    const EI = tab.M[1] / (tab.kdMax / (tab.M.length - 1) ** 2 / this.mat.diameter);
    for (let col = 0; col < 3; col++) for (let i = 1 + col; i < n - 1; i += 3) {
      if (broken[i - 1] || broken[i]) continue;
      // a taut rope running over a bar is bent by the bar, not by its nodes' turning
      if ((this.wrapSide[i - 1] || this.wrapSide[i]) && Math.max(this.tension[i - 1], this.tension[i]) > WRAP_LOSS_T) continue;
      const l1 = L0[i - 1], l2 = L0[i], a = l2 / (l1 + l2), b = 1 - a, c = (l1 + l2) / (l1 * l2);
      const weff = w[i] + a * a * w[i - 1] + b * b * w[i + 1];
      if (weff === 0) continue;
      const g = 1 / (weff + 1 / (BEND_LOSS * h * EI / (0.5 * (l1 + l2)) * c * c));
      for (let q = 3 * i; q < 3 * i + 3; q++) {
        const l = -(a * (v[q] - v[q - 3]) - b * (v[q + 3] - v[q])) * g;
        v[q] += w[i] * l; v[q - 3] -= a * w[i - 1] * l; v[q + 3] -= b * w[i + 1] * l;
      }
    }
  }

  // tension of segment k at strain eps (net of creep): first loading above the largest strain
  // reached so far, else the unloading / reloading branch; times the rate factor (mat.time)
  // commit = false: a probe that leaves the law's anchoring state alone (SegmentLaw.force)
  segTension(k: number, eps: number, commit = true) {
    const f = this.lawTension(k, eps, commit);
    return this.mat.time ? this.rateFactor[k] * f : f;
  }

  private lawTension(k: number, eps: number, commit = true) {
    const em = this.epsMax[k];
    if (this.laws && this.useLawCache) return this.laws[k].force(eps, em, this.epsRev[k], this.dir[k], commit);
    const br = this.mat.branch;
    if (br) return eps >= em ? br(eps, eps, this.epsRev[k], 1) : br(eps, em, this.epsRev[k], this.dir[k]);
    if (eps >= em) return this.mat.tension(eps);
    const es = this.epsSet[k];
    return eps <= es ? 0 : this.mat.tension(em) * (eps - es) / (em - es);
  }

  // Tension = the force the solver applied (-lambda / h^2: elastic + Kelvin-Voigt part), not
  // the material law at the current segment length. After a few iterations the positions keep
  // a small nonlinear residual (moving nodes along last iteration's normals changes lengths to
  // second order); a stiff rope reads it as kN: 0.1 mm on a 37 mm steel segment is 8 kN. Such
  // phantom peaks broke steel ropes over a bar or while whipping. The strain is used only for
  // the loading history, and then no further than the solver's force supports.
  private updateTension(h: number) {
    const m = this.n - 1;
    let due = 0, dueK = -1;   // the most overloaded segment due to break
    for (let k = 0; k < m; k++) {
      if (this.broken[k]) { this.tension[k] = 0; continue; }
      const T = Math.max(0, -this.lam[k] / (h * h));
      let eps = this.segLen[k] / this.L0[k] - 1 - this.creep[k];   // the strain the law sees
      if (this.mat.branch) {
        // Learned law (~10 us per call): one evaluation per segment and substep. It gives the
        // secant stiffness for the next substep's solve and, past the largest strain so far,
        // the strain the solver force corresponds to (linear between the old maximum and now).
        const es = this.epsSet[k];
        const F = eps > es ? this.segTension(k, eps) : 0;
        const em = this.epsMax[k];
        if (eps > em) {
          if (F > T && F > this.fMax[k]) eps = em + (eps - em) * Math.max(0, (T - this.fMax[k]) / (F - this.fMax[k]));
          if (eps > em) { this.epsMax[k] = eps; this.fMax[k] = Math.min(F, T); this.epsSet[k] = this.mat.setStrain(eps); }
        }
        this.kSec[k] = Math.max(F / (Math.max(eps - es, 1e-4) * this.L0[k]), this.k0[k]);
      } else if (eps > this.epsMax[k]) {
        if (this.mat.tension(eps) > T) {   // strain the force corresponds to (bisection)
          let lo = 0, hi = eps;
          for (let it = 0; it < 30; it++) {
            const mid = (lo + hi) / 2;
            if (this.mat.tension(mid) < T) lo = mid; else hi = mid;
          }
          eps = lo;
        }
        if (eps > this.epsMax[k]) { this.epsMax[k] = eps; this.epsSet[k] = this.mat.setStrain(eps); }
      }
      // Load reversals, detected on a low-pass filtered strain (~10 ms) with a dead band: the
      // solver leaves a fast segment-scale jitter that is not a loading history. Unfiltered, it
      // flagged hundreds of reversals per segment and second and made the learned law rebuild
      // its tables (6000 network calls per frame instead of a few).
      // A slack segment is shorter than its set length only through the chain's geometry (a
      // rope is not compressed): the material sits at its set strain. Raw, a bunched slack rope
      // recorded reversals at strains down to -1 %, outside anything the network was trained on,
      // and the next catch then ran on a branch that depended on the chaotic slack motion (a steel
      // catch peaked at 11.6 or 13.3 kN on the GPU and the CPU).
      const eh = Math.max(eps, this.epsSet[k]);
      const ef = (this.epsF[k] += (eh - this.epsF[k]) * Math.min(1, h / 0.01));
      const tol = this.mat.reversalTol ?? 2e-4;
      if (this.dir[k] > 0) {
        if (ef > this.epsExt[k]) { this.epsExt[k] = ef; this.tExt[k] = this.time; }
        else if (ef < this.epsExt[k] - tol) { this.dir[k] = -1; this.epsRev[k] = this.epsExt[k]; this.epsExt[k] = ef; this.tExt[k] = this.time; }
      } else {
        if (ef < this.epsExt[k]) { this.epsExt[k] = ef; this.tExt[k] = this.time; }
        else if (ef > this.epsExt[k] + tol) {
          this.dir[k] = 1; this.epsRev[k] = this.epsExt[k];
          this.legE0[k] = this.epsExt[k]; this.legT0[k] = this.tExt[k];   // a loading leg starts
          this.epsExt[k] = ef; this.tExt[k] = this.time;
        }
      }
      const te = this.mat.time;
      if (te) {
        // mean strain rate of the current cycle: strain gained in the last loading leg over the
        // time since that leg began (while unloading, the leg's amplitude over a growing time)
        const amp = (this.dir[k] > 0 ? ef : this.epsRev[k]) - this.legE0[k];
        this.rate[k] = Math.max(amp, 0) / Math.max(this.time - this.legT0[k], h, RATE_T_MIN);
        this.rateFactor[k] = rateFactorStep(this.rateFactor[k], stiffnessFactor(te, this.rate[k]), h);
        this.creep[k] = creepStep(te, this.creep[k], T / this.mat.mbl, Math.max(eps, 0), h);
      }
      // The peak counts a tension held for two substeps. A segment between two nodes stuck on a
      // pole moves almost only through its own stretch, so a coil pulled hard read, for one
      // substep (0.7 ms), up to 114 kN on a steel rope pulled by a 0.6 kN hand; the break rule
      // (below) never counted such a spike and the peak shown no longer does either.
      const Ts = Math.min(T, this.tension[k]);
      this.tension[k] = T;
      if (Ts > this.peak) this.peak = Ts;
      if (this.brokeAt < 0 && Ts > this.peakBeforeBreak) this.peakBeforeBreak = Ts;
      // break after the overload has lasted a few substeps (~2 ms): single-substep spikes
      // from the discrete snap-back of an already broken rope are filtered out
      this.over[k] = T > this.strength[k] * this.bendFactor[k] ? this.over[k] + 1 : 0;
      if (this.over[k] >= 3 && this.breakHold <= 0) {
        const r = T / (this.strength[k] * this.bendFactor[k]);
        if (r > due) { due = r; dueK = k; }
      }
    }
    // Of several segments due at once only the most overloaded breaks: the break relieves the
    // rope, so the others' overload counts start again. A fast load (the four-rope scene's
    // weight rising ~1 t/s) took two segments over their strength together, and both went in
    // the same step, below the tension they were rated for.
    if (dueK >= 0) {
      this.broken[dueK] = 1; this.kickNext.push(dueK);
      if (this.brokeAt < 0) this.brokeAt = dueK;
      this.over.fill(0);
      this.breakHold = BREAK_HOLD;
    } else this.breakHold = Math.max(0, this.breakHold - h);
  }

  ropeLength() {
    let L = 0;
    for (let k = 0; k < this.n - 1; k++) L += this.geom(k);
    return L;
  }
}

const sn = [0, 0, 0, 0, 0], s0 = [0, 0, 0, 0, 0];
/** Contact between the straight segments i of A and j of B, which may be the same rope: its
 *  correction goes to their selfD (Chain.selfContacts has the reasoning). */
export function pairContact(A: Chain, i: number, B: Chain, j: number, gap: number, h: number, open: boolean) {
  const a = 3 * i, b = 3 * j;
    closest(A.x, a, b, sn, B.x);
    if (sn[2] ** 2 + sn[3] ** 2 + sn[4] ** 2 >= gap * gap) {
      // apart now; crossed within the substep only if the side changed (below)
      if (!(sn[0] > 0 && sn[0] < 1 && sn[1] > 0 && sn[1] < 1)) return;
    }
    closest(open ? A.x : A.p, a, b, s0, open ? B.x : B.p);
    const s = sn[0], t = sn[1];
    const d = Math.hypot(sn[2], sn[3], sn[4]), d0 = Math.hypot(s0[2], s0[3], s0[4]);
    const inner = s > 0 && s < 1 && t > 0 && t < 1;
    let crossed = inner && s0[0] > 0 && s0[0] < 1 && s0[1] > 0 && s0[1] < 1 && sn[2] * s0[2] + sn[3] * s0[3] + sn[4] * s0[4] < 0;
    if (crossed) {   // by motion through each other, not by turning through parallel
      let m = 0;
      for (let q = 0; q < 3; q++) {
        m += s0[2 + q] * ((1 - t) * (B.x[b + q] - B.p[b + q]) + t * (B.x[b + 3 + q] - B.p[b + 3 + q])
          - (1 - s) * (A.x[a + q] - A.p[a + q]) - s * (A.x[a + 3 + q] - A.p[a + 3 + q]));
      }
      crossed = m < -0.5 * (d + d0) * d0;
    }
    if (d >= gap && !crossed) return;
    let nx = 0, ny = 0, nz = 0;
    if (d > 1e-7) { const f = (crossed ? -1 : 1) / d; nx = sn[2] * f; ny = sn[3] * f; nz = sn[4] * f; }
    else if (d0 > 1e-7) { nx = s0[2] / d0; ny = s0[3] / d0; nz = s0[4] / d0; }
    else ny = 1;
  push(A, i, B, j, s, t, nx, ny, nz, crossed ? -d : d, d0, gap, open ? 0 : SELF_MU, h, open);
}
// the contact at the fractions s and t, normal n from i to j, separation now and at the start
function push(A: Chain, i: number, B: Chain, j: number, s: number, t: number, nx: number, ny: number, nz: number, sep: number, sep0: number, gap: number, mu: number, h: number, open: boolean) {
  const a = 3 * i, b = 3 * j;
  // (open: the overlap itself, opened a step; else no closer than the substep started)
  const pen = Math.min(gap, open ? sep0 + Math.max(SELF_OPEN * h, SELF_BACK * (gap - sep0)) : sep0) - sep;
  if (pen <= 0) return;
  const b0 = 1 - s, b1 = s, b2 = 1 - t, b3 = t;
  const W = A.w[i] * b0 * b0 + A.w[i + 1] * b1 * b1 + B.w[j] * b2 * b2 + B.w[j + 1] * b3 * b3;
  if (W === 0) return;
  // tangential motion of j's point against i's in this substep, cut by mu x depth
  let cx = 0, cy = 0, cz = 0;
  if (mu > 0) {
    const rel = (q: number) => b2 * (B.x[b + q] - B.p[b + q]) + b3 * (B.x[b + 3 + q] - B.p[b + 3 + q]) - b0 * (A.x[a + q] - A.p[a + q]) - b1 * (A.x[a + 3 + q] - A.p[a + 3 + q]);
    cx = rel(0); cy = rel(1); cz = rel(2);
    const dn = cx * nx + cy * ny + cz * nz;
    cx -= dn * nx; cy -= dn * ny; cz -= dn * nz;
    const dt = Math.hypot(cx, cy, cz), f = dt > 1e-12 ? Math.min(1, mu * pen / dt) : 0;
    cx *= f; cy *= f; cz *= f;
  }
  const l = SELF_RELAX / W;
  cx = (nx * pen - cx) * l; cy = (ny * pen - cy) * l; cz = (nz * pen - cz) * l;
  A.touched = B.touched = true;
  const add = (D: Float64Array, o: number, f: number) => { D[o] += f * cx; D[o + 1] += f * cy; D[o + 2] += f * cz; };
  add(A.selfD, a, -A.w[i] * b0); add(A.selfD, a + 3, -A.w[i + 1] * b1); add(B.selfD, b, B.w[j] * b2); add(B.selfD, b + 3, B.w[j + 1] * b3);
}

/** Nearest points of the segments from node offsets a (a..a+3) and b in q: their fractions s, t and
 *  the vector from the first to the second, into out. */
export function closest(q: ArrayLike<number>, a: number, b: number, out: number[], r = q) {
  const ux = q[a + 3] - q[a], uy = q[a + 4] - q[a + 1], uz = q[a + 5] - q[a + 2];
  const vx = r[b + 3] - r[b], vy = r[b + 4] - r[b + 1], vz = r[b + 5] - r[b + 2];
  const rx = q[a] - r[b], ry = q[a + 1] - r[b + 1], rz = q[a + 2] - r[b + 2];
  const A = Math.max(ux * ux + uy * uy + uz * uz, 1e-18), E = Math.max(vx * vx + vy * vy + vz * vz, 1e-18);
  const B = ux * vx + uy * vy + uz * vz, c = ux * rx + uy * ry + uz * rz, f = vx * rx + vy * ry + vz * rz;
  const den = A * E - B * B, cl = (y: number) => Math.min(1, Math.max(0, y));
  let s = den > 1e-6 * A * E ? cl((B * f - c * E) / den) : 0.5;   // (parallel: the middle)
  const t = cl((B * s + f) / E);
  s = cl((B * t - c) / A);
  out[0] = s; out[1] = t;
  out[2] = t * vx - s * ux - rx; out[3] = t * vy - s * uy - ry; out[4] = t * vz - s * uz - rz;
}

/** The segment nearest to breaking: [segment, tension over local strength]. */
export function weakest(c: { n: number; tension: ArrayLike<number>; strength: ArrayLike<number>; bendFactor: ArrayLike<number>; broken: ArrayLike<number> }): [number, number] {
  let k0 = 0, q0 = 0;
  for (let k = 0; k < c.n - 1; k++) {
    const q = c.broken[k] ? 0 : c.tension[k] / (c.strength[k] * c.bendFactor[k]);
    if (q > q0) { q0 = q; k0 = k; }
  }
  return [k0, q0];
}
