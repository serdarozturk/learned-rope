// The jumper's body: 14 rigid parts on ball joints and hinges, hung by the ankles from the cord's
// ring. XPBD rigid bodies (Mueller et al. 2020, "Detailed Rigid Body Simulation with Extended
// Position Based Dynamics"), one iteration per small substep. No three.js: it runs in the worker.
//
//  * Masses: de Leva 1996 (shares of the body weight). Weight above 75 kg goes mostly to the trunk.
//  * Joints: ranges of motion as cones or hinge angles, passive damping, and muscles that pull
//    towards a posture with limited torque. The posture is what a jumper wants (arms out in free
//    fall, loose while hanging); what the limbs do follows from the load.
//  * Air and water act on every part by its own area, speed and direction.
//
// Rest pose = the model's (T-pose, metres, y up, facing +z). A part's quaternion turns it from there.
import { BUNGEE } from '../rope/bungeeShape';
import type { Solids } from '../rope/solids';

export const PARTS = ['pelvis', 'spine', 'chest', 'head', 'upperarmL', 'upperarmR', 'forearmL', 'forearmR', 'handL', 'handR', 'thighL', 'thighR', 'shinL', 'shinR'] as const;
export const NB = PARTS.length;
const RING = NB;                         // the cord's ring with sling and cuffs: a point mass
const G = 9.81, RHO = 1.2;
const SLING = 0.25;                      // m, ring to a cuff
const CUFFS = 0.15;                      // m between the cuffs

type V3 = readonly [number, number, number];
type Q = [number, number, number, number];
const qmul = (a: Q, b: Q): Q => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
const about = (ax: V3, t: number): Q => { const s = Math.sin(t / 2); return [ax[0] * s, ax[1] * s, ax[2] * s, Math.cos(t / 2)]; };
const X: V3 = [1, 0, 0], Y: V3 = [0, 1, 0], Z: V3 = [0, 0, 1];
const clamp = (x: number, a: number, b: number) => Math.min(Math.max(x, a), b);
const ease = (x: number) => { const t = clamp(x, 0, 1); return t * t * (3 - 2 * t); };

interface Part { m: number; extra: number; c: V3; axis: 0 | 1; L: number; r: number; grow: number; rho: number }
// m, extra: shares of the weight up to 75 kg and above; c: centre of mass; L, r: length along the axis
// and radius at 75 kg; grow: share of the girth growth it takes; rho: density over water's
const arm = (s: number): [Part, Part, Part] => [
  { m: 0.0271, extra: 0.030, c: [s * 0.310, 1.410, -0.028], axis: 0, L: 0.28, r: 0.048, grow: 0.8, rho: 1.0 },
  { m: 0.0162, extra: 0.012, c: [s * 0.565, 1.405, -0.026], axis: 0, L: 0.25, r: 0.040, grow: 0.4, rho: 1.05 },
  { m: 0.0061, extra: 0.002, c: [s * 0.785, 1.402, -0.014], axis: 0, L: 0.18, r: 0.036, grow: 0.1, rho: 1.05 }];
const leg = (s: number): [Part, Part] => [
  { m: 0.1316, extra: 0.110, c: [s * 0.098, 0.735, 0.001], axis: 1, L: 0.42, r: 0.078, grow: 1, rho: 1.03 },
  { m: 0.0550, extra: 0.030, c: [s * 0.108, 0.290, -0.005], axis: 1, L: 0.45, r: 0.054, grow: 0.6, rho: 1.05 }];
const [uL, fL, hL] = arm(1), [uR, fR, hR] = arm(-1), [tL, sL] = leg(1), [tR, sR] = leg(-1);
const P: Part[] = [
  { m: 0.1117, extra: 0.17, c: [0, 0.985, -0.005], axis: 1, L: 0.18, r: 0.150, grow: 1, rho: 1.0 },
  { m: 0.1633, extra: 0.30, c: [0, 1.150, 0.000], axis: 1, L: 0.18, r: 0.140, grow: 1.3, rho: 0.95 },
  { m: 0.1596, extra: 0.15, c: [0, 1.340, -0.012], axis: 1, L: 0.24, r: 0.155, grow: 0.7, rho: 0.70 },
  { m: 0.0734, extra: 0.012, c: [0, 1.650, 0.000], axis: 1, L: 0.26, r: 0.115, grow: 0, rho: 0.95 },
  uL, uR, fL, fR, hL, hR, tL, tR, sL, sR];
const RING_SHARE = 0.04;                 // cuffs, sling, ring and the end of the bundle

interface Joint {
  a: number; b: number; p: V3;           // parent, child, point in the rest pose
  hinge?: V3; lo?: number; hi?: number;  // hinge axis and range (rad), or
  dir?: V3; cone?: V3; open?: number;    // the child's direction kept inside a cone fixed to the parent
  c: number;                             // N m s/rad, passive damping
  tau: number;                           // N m, most the muscles give
}
const side = (s: number, i: number): Joint[] => [
  { a: 2, b: 4 + i, p: [s * 0.175, 1.415, -0.022], dir: [s, 0, 0], cone: [s * 0.725, 0.18, 0.665], open: 1.66, c: 1.6, tau: 60 },
  { a: 4 + i, b: 6 + i, p: [s * 0.455, 1.405, -0.034], hinge: [0, -s, 0], lo: 0.02, hi: 2.4, c: 0.5, tau: 40 },
  { a: 6 + i, b: 8 + i, p: [s * 0.705, 1.405, -0.018], dir: [s, 0, 0], cone: [s, 0, 0], open: 1.1, c: 0.03, tau: 5 },
  { a: 0, b: 10 + i, p: [s * 0.092, 0.915, -0.005], dir: [0, -1, 0], cone: [s * 0.10, -0.66, 0.745], open: 1.10, c: 9, tau: 180 },
  { a: 10 + i, b: 12 + i, p: [s * 0.105, 0.500, 0.008], hinge: X, lo: 0.0, hi: 2.4, c: 4, tau: 150 }];
const JOINTS: Joint[] = [
  { a: 0, b: 1, p: [0, 1.065, -0.010], dir: Y, cone: [0, 0.98, 0.199], open: 0.50, c: 14, tau: 200 },
  { a: 1, b: 2, p: [0, 1.240, -0.010], dir: Y, cone: [0, 0.98, 0.199], open: 0.45, c: 14, tau: 200 },
  { a: 2, b: 3, p: [0, 1.500, -0.018], dir: Y, cone: [0, 1, 0], open: 0.85, c: 1.5, tau: 35 },
  ...side(1, 0), ...side(-1, 1)];
const NJ = JOINTS.length;
const CUFF: V3[] = [[0.112, 0.150, -0.022], [-0.112, 0.150, -0.022]];
// points of the arms kept out of head and trunk: part, point in the rest pose, radius
const TOUCH: [number, V3, number][] = [1, -1].flatMap((s, i): [number, V3, number][] => [
  [4 + i, [s * 0.43, 1.405, -0.03], 0.045], [6 + i, [s * 0.58, 1.405, -0.026], 0.040], [6 + i, [s * 0.69, 1.405, -0.02], 0.035], [8 + i, [s * 0.84, 1.402, -0.012], 0.03]]);
const SOLID: [number, number][] = [[0, 0.14], [1, 0.13], [2, 0.14], [3, 0.135]];   // part, radius

/** Joint turns (child relative to parent) and muscle stiffness (N m/rad) of a posture. */
interface Posture { q: Q[]; k: Float64Array }
interface Pose { kneel: number; hip: number; fwd: number; lift: number; elbow: number; arch: number; look: number }
function turns(p: Pose, out: Q[]) {
  out[0] = about(X, 0.5 * p.arch); out[1] = about(X, 0.5 * p.arch); out[2] = about(X, p.look);
  for (const [s, o] of [[1, 3], [-1, 8]] as const) {
    out[o] = qmul(about(Z, s * p.lift), about(Y, -s * p.fwd));
    out[o + 1] = about(Y, -s * p.elbow);
    out[o + 2] = about(Z, s * 0.08);
    out[o + 3] = qmul(about(Z, -s * 0.045), about(X, -0.85 * p.kneel - p.hip));
    out[o + 4] = about(X, 1.55 * p.kneel);
  }
}

// The right arm holding a camera on a stick (joints 8-10): reaching ahead at breast height, thumb up.
// Unlike the other limbs it stays tensed all through the jump, and is damped (c, N m s/rad) at 0.6 of
// critical: with the other limbs' damping it swung twice after the catch like a spring. The stick
// itself weighs nothing here.
const STICK = { fwd: 1.30, up: 0.02, elbow: 0.22, roll: 0.75, bend: 0.50, k: [150, 70, 14], tau: 12, c: [9, 2.8, 0.3] };
function stickArm(out: Q[]) {
  out[8] = qmul(about(X, -STICK.up), qmul(about(Y, STICK.fwd), about(X, -STICK.roll)));
  out[9] = about(Y, STICK.elbow);
  out[10] = qmul(about(X, -STICK.roll), about(Y, -STICK.bend));     // bent towards the little finger
}

// --- the leap: on the platform the feet stand and the legs push
const TK = 0.08, D0 = 0.195;             // s the push starts, m the knees bend
const drop = (k: number) => 0.415 * (1 - Math.cos(0.85 * k)) + 0.41 * (1 - Math.cos(0.70 * k));
function kneelAt(t: number) {
  const T = BUNGEE.push - TK, a = BUNGEE.leap[1] / T;
  const d = t < TK ? D0 * ease((t + 0.50) / (0.50 + TK)) : D0 - 0.5 * a * (t - TK) ** 2;
  let lo = 0.03, hi = 1.4;
  for (let i = 0; i < 24; i++) { const m = 0.5 * (lo + hi); if (drop(m) < d) lo = m; else hi = m; }
  return lo;
}

export class Ragdoll {
  readonly x = new Float64Array(3 * (NB + 1));     // centres of mass, then the ring
  readonly q = new Float64Array(4 * NB);
  readonly v = new Float64Array(3 * (NB + 1));
  readonly w = new Float64Array(3 * NB);
  readonly m = new Float64Array(NB + 1);
  private readonly ii = new Float64Array(3 * NB);  // inverse inertia, part axes
  private readonly r = new Float64Array(NB);
  private readonly x0 = new Float64Array(3 * (NB + 1));
  private readonly q0 = new Float64Array(4 * NB);
  private readonly want: Posture = { q: Array.from({ length: NJ }, (): Q => [0, 0, 0, 1]), k: new Float64Array(NJ) };
  private free = 1;                                // 0..1: weightless, as the jumper feels it
  private effort = 1;                              // fades after the first catch
  wet = false;
  solids: Solids | null = null;                    // the bridge
  private near: number[] = [];

  constructor(readonly kg: number, readonly substeps = 32 /* per 1/60 s */, readonly stick = false) {
    const base = Math.min(kg, 75), over = Math.max(kg - 75, 0), girth = Math.sqrt(kg / 75) - 1;
    let sum = 0, extra = 0;
    for (const p of P) { sum += p.m; extra += p.extra; }
    P.forEach((p, i) => {
      const m = this.m[i] = (1 - RING_SHARE) * ((base * p.m) / sum + (over * p.extra) / extra);
      const r = this.r[i] = p.r * (1 + p.grow * girth);
      const along = 0.5 * m * r * r, across = (m * (3 * r * r + p.L * p.L)) / 12;
      for (let a = 0; a < 3; a++) this.ii[3 * i + a] = 1 / (a === p.axis ? along : across);
    });
    this.m[RING] = RING_SHARE * kg;
    this.stand(-BUNGEE.hold);
  }

  /** The body on the platform t s after the push-off starts (< 0: waiting), feet on the edge. */
  stand(t: number) {
    const k = kneelAt(t), c = ease((t + 0.5) / 0.55) * (1 - ease((t - 0.05) / 0.33)), u = Math.max((t + 0.35) / (BUNGEE.push + 0.35), 0);
    const br = Math.sin(t * 1.9);
    // arms held out, swung down and back with the knees, then up and forward with the push
    turns({ kneel: k, hip: 0.25 * c, fwd: 0.05 - 0.45 * c + 0.45 * ease((t - 0.1) / 0.28), lift: -0.06 + 0.02 * br - 0.75 * c + 0.30 * ease((t - 0.1) / 0.28), elbow: 0.12 + 0.2 * c, arch: 0.02 * br + 0.30 * c, look: 0.24 - 0.35 * ease((t + 0.3) / 0.5) }, this.want.q);
    if (this.stick) stickArm(this.want.q);
    const lean = 0.03 + 0.47 * u * u + 0.006 * Math.sin(t * 2.6);
    const root = qmul(about(Z, -lean), qmul(about(Y, Math.PI / 2), about(X, 0.12 * c)));
    this.x.set([0, 0, 0], 0); this.q.set(root, 0);
    const pa = [0, 0, 0], pb = [0, 0, 0];
    JOINTS.forEach((j, i) => {
      const o = 4 * j.a, qa: Q = [this.q[o], this.q[o + 1], this.q[o + 2], this.q[o + 3]];
      this.q.set(qmul(qa, this.want.q[i]), 4 * j.b);
      this.point(j.a, j.p, pa); this.arm(j.b, j.p, pb);
      for (let a = 0; a < 3; a++) this.x[3 * j.b + a] = pa[a] + pb[a] * -1;
    });
    this.point(12, CUFF[0], pa); this.point(13, CUFF[1], pb);
    const e = ease((t - 0.1) / 0.28), R = BUNGEE.ring;
    const at = [R[0] - 0.20 + 0.03 * e, R[1] + 0.135 + 0.05 * e, R[2]];
    for (let i = 0; i < NB; i++) for (let a = 0; a < 3; a++) this.x[3 * i + a] += at[a] - 0.5 * (pa[a] + pb[a]);
    this.x.set(R, 3 * RING);
  }

  /** Off the platform: the parts keep the speeds of the push, the whole leaves with the leap's. */
  leap() {
    const e = 0.004, T = BUNGEE.push;
    this.stand(T - e);
    const xa = this.x.slice(), qa = this.q.slice();
    this.stand(T);
    const c = [0, 0, 0];
    let M = 0;
    for (let i = 0; i < NB; i++) {
      for (let a = 0; a < 3; a++) { this.v[3 * i + a] = (this.x[3 * i + a] - xa[3 * i + a]) / e; c[a] += this.m[i] * this.v[3 * i + a]; }
      M += this.m[i];
      this.spin(i, qa, e);
    }
    const L = [BUNGEE.leap[0], BUNGEE.leap[1], 0];
    for (let i = 0; i < NB; i++) for (let a = 0; a < 3; a++) this.v[3 * i + a] += L[a] - c[a] / M;
    this.v.fill(0, 3 * RING);
  }

  /** Centre of mass of body and ring. */
  com(out: number[] | Float32Array, o = 0) {
    let M = 0, a = 0, b = 0, c = 0;
    for (let i = 0; i <= NB; i++) { const m = this.m[i]; M += m; a += m * this.x[3 * i]; b += m * this.x[3 * i + 1]; c += m * this.x[3 * i + 2]; }
    out[o] = a / M; out[o + 1] = b / M; out[o + 2] = c / M;
    return out;
  }

  /** World place of a point given in the rest pose. */
  point(i: number, p: V3, out: number[]) {
    this.arm(i, p, out);
    out[0] += this.x[3 * i]; out[1] += this.x[3 * i + 1]; out[2] += this.x[3 * i + 2];
    return out;
  }

  /** One step of dt with the cord's force f (N) on the ring; load: that force over the weight. */
  step(dt: number, f: readonly number[], load: number) {
    this.posture(dt, load);
    if (this.solids) {
      // boxes within the body's reach (1.4 m round the pelvis and the way of this step)
      const s = Math.hypot(this.v[0], this.v[1], this.v[2]);
      this.solids.around(this.x, 0, this.x, 0, 1.4 + 1.5 * s * dt, this.near);
    }
    const S = Math.max(6, Math.ceil(this.substeps * dt * 60 - 1e-6)), h = dt / S;
    for (let s = 0; s < S; s++) this.sub(h, f);
  }

  /** What the jumper wants: arms out and ahead in free fall; loose while the cord pulls. */
  private posture(dt: number, load: number) {
    const slow = 1 - Math.exp(-dt / 0.18);          // about a reaction time
    this.free += (clamp(1 - load / 0.7, 0, 1) - this.free) * slow;
    if (load > 1) this.effort += (0.45 - this.effort) * (1 - Math.exp(-dt / 1.5));
    const f = this.free, e = f * this.effort;
    turns({ kneel: 0.10 + 0.22 * f * (1 - this.effort), hip: 0.10 * (1 - f), fwd: 0.62 + 0.42 * e, lift: 0.75 - 0.42 * f, elbow: 0.42 - 0.14 * e, arch: 0.12 - 0.34 * e, look: 0.05 - 0.38 * e }, this.want.q);
    const k = this.want.k;
    k[0] = k[1] = 70 + 110 * e; k[2] = 12 + 24 * e;
    for (const o of [3, 8]) { k[o] = 7 + 48 * e; k[o + 1] = 3.5 + 18 * e; k[o + 2] = 0.5 + 1.2 * e; k[o + 3] = 35 + 90 * e; k[o + 4] = 18 + 50 * e; }
    if (this.stick) { stickArm(this.want.q); STICK.k.forEach((s, i) => { k[8 + i] = s; }); }
  }

  private sub(h: number, f: readonly number[]) {
    const { x, q, v, w, m, x0, q0, ii } = this;
    x0.set(x); q0.set(q);
    this.flow(h);
    for (let a = 0; a < 3; a++) v[3 * RING + a] += (h * f[a]) / m[RING];
    const L = T1;
    for (let i = 0; i <= NB; i++) {
      v[3 * i + 1] -= G * h;
      for (let a = 0; a < 3; a++) x[3 * i + a] += h * v[3 * i + a];
      if (i === RING) continue;
      // free turning keeps the angular momentum: w += h I^-1 (I w x w)
      const o = 3 * i;
      this.toPart(i, w[o], w[o + 1], w[o + 2], L);
      const [a, b, c] = L, A = 1 / ii[o], B = 1 / ii[o + 1], C = 1 / ii[o + 2];
      L[0] = a + (h * (B - C) * b * c) / A; L[1] = b + (h * (C - A) * c * a) / B; L[2] = c + (h * (A - B) * a * b) / C;
      this.toWorld(i, L[0], L[1], L[2], L);
      w[o] = L[0]; w[o + 1] = L[1]; w[o + 2] = L[2];
      this.turn(i, h * L[0], h * L[1], h * L[2]);
    }
    // --- sling: two straps, pull only; the cuffs side by side
    for (let s = 0; s < 2; s++) {
      this.arm(12 + s, CUFF[s], R1);
      const o = 3 * (12 + s), dx = x[o] + R1[0] - x[3 * RING], dy = x[o + 1] + R1[1] - x[3 * RING + 1], dz = x[o + 2] + R1[2] - x[3 * RING + 2];
      const l = Math.hypot(dx, dy, dz);
      if (l > SLING) { const c = (SLING - l) / l; this.push(RING, ZERO, 12 + s, R1, c * dx, c * dy, c * dz, 2e-6 / (h * h)); }
    }
    this.arm(12, CUFF[0], R1); this.arm(13, CUFF[1], R2);
    {
      const dx = x[39] + R2[0] - x[36] - R1[0], dy = x[40] + R2[1] - x[37] - R1[1], dz = x[41] + R2[2] - x[38] - R1[2], l = Math.hypot(dx, dy, dz) || 1, c = (CUFFS - l) / l;
      this.push(12, R1, 13, R2, c * dx, c * dy, c * dz, 1e-5 / (h * h));
    }
    // --- joints, from the ankles to the hands
    for (let n = 0; n < NJ; n++) this.joint(ORDER[n], h);
    this.touch(h);
    if (this.near.length) this.bump();
    for (let i = 0; i <= NB; i++) {
      for (let a = 0; a < 3; a++) v[3 * i + a] = (x[3 * i + a] - x0[3 * i + a]) / h;
      if (i < NB) this.spin(i, q0, h);
    }
    // passive damping of the joints
    for (let n = 0; n < NJ; n++) {
      const j = JOINTS[n], a = 3 * j.a, b = 3 * j.b, dx = w[b] - w[a], dy = w[b + 1] - w[a + 1], dz = w[b + 2] - w[a + 2], l = Math.hypot(dx, dy, dz);
      if (l < 1e-9) continue;
      const c = this.stick && n >= 8 && n <= 10 ? STICK.c[n - 8] : j.c * (1 + 0.6 * this.want.k[n] / SOFT[n]);   // tense muscles damp more
      this.invI(j.a, dx / l, dy / l, dz / l, T1); this.invI(j.b, dx / l, dy / l, dz / l, T2);
      const W = (T1[0] * dx + T1[1] * dy + T1[2] * dz + T2[0] * dx + T2[1] * dy + T2[2] * dz) / l, p = (c * h * l) / (1 + c * h * W);
      for (let d = 0; d < 3; d++) { w[a + d] += p * T1[d]; w[b + d] -= p * T2[d]; }
    }
  }

  private joint(n: number, h: number) {
    const j = JOINTS[n], { q, x } = this, A = j.a, B = j.b, h2 = h * h;
    const a = 4 * A, b = 4 * B;
    if (j.hinge) {
      // keep the axes of both parts together, then the angle inside its range
      rot(q, a, j.hinge, T3); rot(q, b, j.hinge, T4);
      this.twist(A, B, T4[1] * T3[2] - T4[2] * T3[1], T4[2] * T3[0] - T4[0] * T3[2], T4[0] * T3[1] - T4[1] * T3[0], 1 / (4000 * h2), Infinity);
      relative(q, a, b, QR);
      let t = 2 * Math.atan2(QR[0] * j.hinge[0] + QR[1] * j.hinge[1] + QR[2] * j.hinge[2], QR[3]);
      if (t > Math.PI) t -= 2 * Math.PI; else if (t < -Math.PI) t += 2 * Math.PI;
      const over = t < j.lo! ? j.lo! - t : t > j.hi! ? j.hi! - t : 0;
      if (over) { rot(q, a, j.hinge, T3); this.twist(A, B, over * T3[0], over * T3[1], over * T3[2], 1 / (900 * h2), Infinity); }
    } else {
      rot(q, a, j.cone!, T3); rot(q, b, j.dir!, T4);
      const d = clamp(T3[0] * T4[0] + T3[1] * T4[1] + T3[2] * T4[2], -1, 1), t = Math.acos(d);
      if (t > j.open!) {
        const cx = T4[1] * T3[2] - T4[2] * T3[1], cy = T4[2] * T3[0] - T4[0] * T3[2], cz = T4[0] * T3[1] - T4[1] * T3[0], l = Math.hypot(cx, cy, cz) || 1, s = (t - j.open!) / l;
        this.twist(A, B, s * cx, s * cy, s * cz, 1 / (LIMIT[n] * h2), Infinity);
      }
    }
    // muscles: towards the wanted turn, with limited torque
    const g = this.want.q[n];
    // e = qA g qB^-1, the turn still missing (world)
    mulTo(q, a, g, QT);
    const bx = -q[b], by = -q[b + 1], bz = -q[b + 2], bw = q[b + 3];
    let ex = QT[3] * bx + QT[0] * bw + QT[1] * bz - QT[2] * by, ey = QT[3] * by - QT[0] * bz + QT[1] * bw + QT[2] * bx, ez = QT[3] * bz + QT[0] * by - QT[1] * bx + QT[2] * bw;
    const ew = QT[3] * bw - QT[0] * bx - QT[1] * by - QT[2] * bz, sn = Math.hypot(ex, ey, ez);
    if (sn > 1e-9) {
      const t = (2 * Math.atan2(sn, Math.abs(ew)) * (ew < 0 ? -1 : 1)) / sn;
      ex *= t; ey *= t; ez *= t;
      this.twist(A, B, ex, ey, ez, 1 / (this.want.k[n] * h2), (this.stick && n === 10 ? STICK.tau : j.tau) * h2);
    }
    // the joint itself
    this.arm(A, j.p, R1); this.arm(B, j.p, R2);
    const oa = 3 * A, ob = 3 * B;
    this.push(A, R1, B, R2, x[oa] + R1[0] - x[ob] - R2[0], x[oa + 1] + R1[1] - x[ob + 1] - R2[1], x[oa + 2] + R1[2] - x[ob + 2] - R2[2], 0);
  }

  /** Arms against head and trunk (spheres). */
  private touch(h: number) {
    const { x } = this;
    for (const [i, p, r] of TOUCH) {
      for (const [k, R] of SOLID) {
        this.arm(i, p, R1);
        const min = r + R * (this.r[k] / P[k].r), dx = x[3 * i] + R1[0] - x[3 * k], dy = x[3 * i + 1] + R1[1] - x[3 * k + 1], dz = x[3 * i + 2] + R1[2] - x[3 * k + 2], l = Math.hypot(dx, dy, dz);
        if (l < min && l > 1e-6) { const c = (min - l) / l; this.push(k, ZERO, i, R1, c * dx, c * dy, c * dz, 5e-5 / (h * h)); }
      }
    }
  }

  /** Every part, as a rounded rod, out of the bridge's beams. */
  private bump() {
    const { x, near } = this, s = this.solids!;
    for (let i = 0; i < NB; i++) {
      const p = P[i], h = Math.max(p.L / 2 - 0.5 * this.r[i], 0), o = 3 * i;
      rot(this.q, 4 * i, p.axis === 0 ? X : Y, T1);
      for (const b of near) {
        for (let a = 0; a < 3; a++) { EA[a] = x[o + a] - h * T1[a]; EB[a] = x[o + a] + h * T1[a]; }
        if (!s.reach(b, EA, 0, EB, 0, this.r[i])) continue;
        const f = this.r[i] - s.d, [nx, ny, nz] = s.nrm, t = (2 * s.t - 1) * h;
        for (let a = 0; a < 3; a++) R1[a] = t * T1[a] - this.r[i] * s.nrm[a];
        cross(R1, nx, ny, nz, T5); this.invI(i, T5[0], T5[1], T5[2], T6);
        const q = f / (1 / this.m[i] + T5[0] * T6[0] + T5[1] * T6[1] + T5[2] * T6[2]), d = q / this.m[i];
        x[o] += d * nx; x[o + 1] += d * ny; x[o + 2] += d * nz;
        this.turn(i, q * T6[0], q * T6[1], q * T6[2]);
      }
    }
  }

  /** Air and water on every part (drag implicit in the speed). */
  private flow(h: number) {
    const { x, q, v, w, m } = this;
    if (x[3 * RING + 1] < 0) {
      // cuffs and sling: padded, about as heavy as water
      v[3 * RING + 1] += G * h;
      for (let a = 0; a < 3; a++) v[3 * RING + a] /= 1 + 4 * h;
    }
    for (let i = 0; i < NB; i++) {
      const p = P[i], r = this.r[i], o = 3 * i, deep = clamp((r - x[o + 1]) / (2 * r), 0, 1);
      if (i === 3 && deep > 0) this.wet = true;
      const rho = RHO * (1 - deep) + 1000 * deep * 0.6;     // (a body at the surface drags less water)
      rot(q, 4 * i, p.axis === 0 ? X : Y, T1);
      const va = v[o] * T1[0] + v[o + 1] * T1[1] + v[o + 2] * T1[2];
      const nx = v[o] - va * T1[0], ny = v[o + 1] - va * T1[1], nz = v[o + 2] - va * T1[2], vn = Math.hypot(nx, ny, nz);
      // across a cylinder Cd 1.0; along it only the ends that meet the air (head and shoulders, hands)
      const kn = 1 / (1 + (0.5 * rho * 1.0 * 2 * r * p.L * vn * h) / m[i]), ka = 1 / (1 + (0.5 * rho * (i === 2 || i === 3 ? 0.5 : 0.25) * Math.PI * r * r * Math.abs(va) * h) / m[i]);
      v[o] = nx * kn + va * ka * T1[0]; v[o + 1] = ny * kn + va * ka * T1[1]; v[o + 2] = nz * kn + va * ka * T1[2];
      if (deep > 0) {
        v[o + 1] += (G * deep * h) / p.rho;
        const s = 1 / (1 + 1.2 * deep * h), sw = 1 / (1 + 5 * deep * h);
        for (let a = 0; a < 3; a++) { v[o + a] *= s; w[o + a] *= sw; }
        if (i === 2) {
          // lungs and harness lift the breast above the back: the body comes to lie face up
          rot(q, 8, Z, T1);
          const lift = 0.07 * m[i] * G * deep * h * 4;
          this.invI(2, -T1[2] * lift, 0, T1[0] * lift, T2);
          for (let a = 0; a < 3; a++) w[o + a] += T2[a];
        }
      }
    }
  }

  // --- rigid body helpers
  private arm(i: number, p: V3, out: number[]) {
    const c = P[i].c;
    T0[0] = p[0] - c[0]; T0[1] = p[1] - c[1]; T0[2] = p[2] - c[2];
    rot(this.q, 4 * i, T0, out);
  }
  private toPart(i: number, a: number, b: number, c: number, out: number[]) {
    const { q } = this, o = 4 * i;
    rotBy(-q[o], -q[o + 1], -q[o + 2], q[o + 3], a, b, c, out);
  }
  private toWorld(i: number, a: number, b: number, c: number, out: number[]) {
    const { q } = this, o = 4 * i;
    rotBy(q[o], q[o + 1], q[o + 2], q[o + 3], a, b, c, out);
  }
  private invI(i: number, a: number, b: number, c: number, out: number[]) {
    this.toPart(i, a, b, c, out);
    this.toWorld(i, out[0] * this.ii[3 * i], out[1] * this.ii[3 * i + 1], out[2] * this.ii[3 * i + 2], out);
  }
  private turn(i: number, a: number, b: number, c: number) {
    const { q } = this, o = 4 * i, x = q[o], y = q[o + 1], z = q[o + 2], w = q[o + 3];
    const nx = x + 0.5 * (a * w + b * z - c * y), ny = y + 0.5 * (b * w + c * x - a * z), nz = z + 0.5 * (c * w + a * y - b * x), nw = w - 0.5 * (a * x + b * y + c * z);
    const l = 1 / Math.hypot(nx, ny, nz, nw);
    q[o] = nx * l; q[o + 1] = ny * l; q[o + 2] = nz * l; q[o + 3] = nw * l;
  }
  /** Turning speed from the attitude h ago. */
  private spin(i: number, q0: Float64Array, h: number) {
    const { q, w } = this, o = 4 * i, ax = -q0[o], ay = -q0[o + 1], az = -q0[o + 2], aw = q0[o + 3], x = q[o], y = q[o + 1], z = q[o + 2], s = q[o + 3];
    const k = ((s * aw - x * ax - y * ay - z * az < 0 ? -1 : 1) * 2) / h;
    w[3 * i] = k * (s * ax + x * aw + y * az - z * ay);
    w[3 * i + 1] = k * (s * ay - x * az + y * aw + z * ax);
    w[3 * i + 2] = k * (s * az + x * ay - y * ax + z * aw);
  }
  /** Moves point rb of b by c relative to point ra of a (al: compliance / h^2). */
  private push(a: number, ra: number[], b: number, rb: number[], cx: number, cy: number, cz: number, al: number) {
    const l = Math.hypot(cx, cy, cz);
    if (l < 1e-12) return;
    const nx = cx / l, ny = cy / l, nz = cz / l;
    let W = 1 / this.m[a] + 1 / this.m[b] + al;
    if (a < NB) { cross(ra, nx, ny, nz, T5); this.invI(a, T5[0], T5[1], T5[2], T6); W += T5[0] * T6[0] + T5[1] * T6[1] + T5[2] * T6[2]; }
    if (b < NB) { cross(rb, nx, ny, nz, T5); this.invI(b, T5[0], T5[1], T5[2], T7); W += T5[0] * T7[0] + T5[1] * T7[1] + T5[2] * T7[2]; }
    const p = l / W, pa = p / this.m[a], pb = p / this.m[b], { x } = this;
    x[3 * a] -= pa * nx; x[3 * a + 1] -= pa * ny; x[3 * a + 2] -= pa * nz;
    x[3 * b] += pb * nx; x[3 * b + 1] += pb * ny; x[3 * b + 2] += pb * nz;
    if (a < NB) this.turn(a, -p * T6[0], -p * T6[1], -p * T6[2]);
    if (b < NB) this.turn(b, p * T7[0], p * T7[1], p * T7[2]);
  }
  /** Turns b by the vector c relative to a (al: compliance / h^2; most: largest angular impulse). */
  private twist(a: number, b: number, cx: number, cy: number, cz: number, al: number, most: number) {
    const l = Math.hypot(cx, cy, cz);
    if (l < 1e-12) return;
    const nx = cx / l, ny = cy / l, nz = cz / l;
    this.invI(a, nx, ny, nz, T6); this.invI(b, nx, ny, nz, T7);
    const W = nx * (T6[0] + T7[0]) + ny * (T6[1] + T7[1]) + nz * (T6[2] + T7[2]), p = Math.min(l / (W + al), most);
    this.turn(a, -p * T6[0], -p * T6[1], -p * T6[2]);
    this.turn(b, p * T7[0], p * T7[1], p * T7[2]);
  }
}

const EA = [0, 0, 0], EB = [0, 0, 0];
const ZERO = [0, 0, 0], T0: [number, number, number] = [0, 0, 0], T1 = [0, 0, 0], T2 = [0, 0, 0], T3 = [0, 0, 0], T4 = [0, 0, 0], T5 = [0, 0, 0], T6 = [0, 0, 0], T7 = [0, 0, 0], R1 = [0, 0, 0], R2 = [0, 0, 0];
const QR: Q = [0, 0, 0, 1], QT: Q = [0, 0, 0, 1];
const ORDER = [7, 12, 6, 11, 0, 1, 2, 3, 8, 4, 9, 5, 10];
const SOFT = [180, 180, 36, 55, 21.5, 1.7, 125, 68, 55, 21.5, 1.7, 125, 68];      // N m/rad, muscles tensed
const LIMIT = [900, 900, 250, 250, 1, 15, 900, 1, 250, 1, 15, 900, 1];              // N m/rad past the range
function rotBy(qx: number, qy: number, qz: number, qw: number, a: number, b: number, c: number, out: number[]) {
  const tx = 2 * (qy * c - qz * b), ty = 2 * (qz * a - qx * c), tz = 2 * (qx * b - qy * a);
  out[0] = a + qw * tx + qy * tz - qz * ty; out[1] = b + qw * ty + qz * tx - qx * tz; out[2] = c + qw * tz + qx * ty - qy * tx;
}
function rot(q: Float64Array, o: number, p: readonly number[], out: number[]) { rotBy(q[o], q[o + 1], q[o + 2], q[o + 3], p[0], p[1], p[2], out); }
function cross(r: number[], x: number, y: number, z: number, out: number[]) { out[0] = r[1] * z - r[2] * y; out[1] = r[2] * x - r[0] * z; out[2] = r[0] * y - r[1] * x; }
function mulTo(q: Float64Array, o: number, g: Q, out: Q) {
  const x = q[o], y = q[o + 1], z = q[o + 2], w = q[o + 3];
  out[0] = w * g[0] + x * g[3] + y * g[2] - z * g[1]; out[1] = w * g[1] - x * g[2] + y * g[3] + z * g[0];
  out[2] = w * g[2] + x * g[1] - y * g[0] + z * g[3]; out[3] = w * g[3] - x * g[0] - y * g[1] - z * g[2];
}
/** qA^-1 qB */
function relative(q: Float64Array, a: number, b: number, out: Q) {
  const x = -q[a], y = -q[a + 1], z = -q[a + 2], w = q[a + 3], X_ = q[b], Y_ = q[b + 1], Z_ = q[b + 2], W_ = q[b + 3];
  out[0] = w * X_ + x * W_ + y * Z_ - z * Y_; out[1] = w * Y_ - x * Z_ + y * W_ + z * X_; out[2] = w * Z_ + x * Y_ - y * X_ + z * W_; out[3] = w * W_ - x * X_ - y * Y_ - z * Z_;
}
