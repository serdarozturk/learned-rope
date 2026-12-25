// The bungee jump's physics, without drawing: run ahead of the picture in a worker
// (demo/bungee/worker.ts) and by the CPU check (tools/bungee_scene.ts).
//
// What it adds to the chain (sources and checks: docs/notes.md, "Bungee jump"):
//  * The jumper's body (demo/bungee/ragdoll.ts): the cord's end carries jointed parts, not a point.
//    Each step the chain gives the cord's force on the ring, the body moves under it, and the ring's
//    new place and speed go back to the chain. Air drag acts on the body's parts; the chain's general
//    velocity drag (0.3 /s, a stand-in for rope damping) is off, it braked the jumper three to four
//    times more than air.
//  * The cord's loss per bounce after the first. The learned law loses 32 % on the first stretch and
//    almost nothing on a repeated full cycle, where the fibre model it was trained on loses 17 %.
//  * Contact of cord and body with the bridge (solids.ts), from the bridge model's own beams.
//  * The sheath lock past the trained range, up to the break (lockedCord). NOT learned.
//
// The same jump on another rope (nylon, polyester, steel: the learned laws as they are, 1 .. n ropes side
// by side) needs none of the cord's extras, but finer steps: a stiff rope stops the jumper in hundredths
// of a second.
import { Chain, G } from './chain';
import type { SegmentLaw } from './learned';
import type { RopeMaterial } from './materials';
import { BUNGEE, bundleRadius, bungeeStart, rigBungee } from './bungeeShape';
import bridge from './bridgeSolids.json';
import { Solids } from './solids';
import { NB, Ragdoll } from '../bungee/ragdoll';

/** Share of the cord force that friction inside the cord adds while it stretches and takes away while
 *  it shortens; a full cycle loses 1 - (1 - a) / (1 + a) = 17 %. */
export const CORD_FRICTION = 0.093;

// Past the trained range: load carried by the locking sheath on top of the rubber (N per cord), over
// the cord's own strain (the free length between the clamps stretches ~1.5 % more than the clamps move).
// To 177 %: mean of seven fibre-level pulls of the 8 mm cord. To 187 %: the pulls with 8 and 16
// iterations. Then straight on to the maker's break load (Robline 8 mm: 1.11 kN): the fibre model does
// not give the break, its pulls broke at the clamp. (docs/notes.md, "The bungee's lock curve")
const RUBBER_SLOPE = 45;               // N per unit strain: 140 % -> 160 % of the pulls
const BREAK_LOAD = 1110;
const LOCK: [number, number][] = [
  [1.65, 0], [1.7, 4], [1.73, 13], [1.75, 27], [1.766, 50], [1.798, 121], [1.838, 222], [1.868, 305], [2.13, 1009],
];
export function lockLoad(e: number) {
  if (e <= LOCK[0][0]) return 0;
  let i = 1;
  while (i < LOCK.length - 1 && e > LOCK[i][0]) i++;
  const [a, fa] = LOCK[i - 1], [b, fb] = LOCK[i];
  return fa + ((fb - fa) * (e - a)) / (b - a);
}

/** The learned shock cord with the sheath lock continued by hand from the end of its trained range
 *  to the break. Inside the trained range it is the learned law, unchanged. */
export function lockedCord(mat: RopeMaterial): RopeMaterial {
  const e0 = mat.trainedStrain!, c = (e: number) => Math.min(e, e0);
  const over = (e: number) => (e > e0 ? RUBBER_SLOPE * (e - e0) + lockLoad(e) : 0);
  return {
    ...mat, mbl: BREAK_LOAD,
    tension: (e) => mat.tension(c(e)) + over(e),
    setStrain: (em) => mat.setStrain(c(em)),
    branch: (e, em, er, dir) => mat.branch!(c(e), c(em), c(er), dir) + over(e),
    segmentLaw: (): SegmentLaw => {
      const law = mat.segmentLaw!() as SegmentLaw;
      return { force: (e, em, er, dir, commit) => law.force(c(e), c(em), c(er), dir, commit) + over(e) };
    },
  };
}

export class BungeeSim {
  readonly chain: Chain;
  t = -BUNGEE.hold;                    // s since the push-off started
  force = 0;                           // N, the bundle on the jumper
  shown = 0;                           // N, for the panel: the largest in the last step while a rope catches (that is
                                       // over within a picture), else the mean (a hanging steel rope trembles)
  peak = 0;                            // N, the largest since the leap
  work = 24;                           // solver steps in the last step
  turned = false;                      // past the lowest point of the first fall
  emax = 0;
  wet = -1;                            // s, when the head met the water after a break (-1: dry)
  readonly body: Ragdoll;
  readonly bridge = new Solids(bridge as number[][]);
  private readonly e: number;
  private readonly r: number;

  readonly isCord: boolean;
  /** While a stiff rope is taut: steps each 1/60 s is made in, and the chain's substeps in each. Rope and
   *  body meet once a step, so a stiff rope on the light ring needs many steps, not many substeps. */
  fine = 48;
  fineSub = 4;
  /** The same after the first catch, which has the largest force: the later, softer ones and the hanging. */
  late = 12;
  private caught = Infinity;           // s, when the rope first came taut

  constructor(readonly mat: RopeMaterial, readonly kg: number, readonly cords: number, seed: number, stick = false) {
    this.isCord = mat.key.startsWith('shockcord');
    const c = this.chain = new Chain(mat, bungeeStart(), seed);
    this.e = c.n - 1;
    rigBungee(c, kg, cords);
    c.drag = 0;
    c.selfGap = 0;   // the bundle passes through itself (its slack loop is metres wide)
    // The one cord stands for the whole bundle, where the cords' scatter averages out: its weakest
    // segment breaks at the mean break load. (With one cord's own random strength, 10 cords broke
    // under anything from 60 to 110 kg.) Where it breaks stays random.
    let weak = Infinity;
    for (const f of c.strength) weak = Math.min(weak, f);
    for (let k = 0; k < c.strength.length; k++) c.strength[k] *= mat.mbl / weak;
    c.grab(this.e);
    this.body = new Ragdoll(kg, undefined, stick);
    const r = bundleRadius(cords, mat.diameter), L = c.L0[0];
    this.r = r;
    c.solids = (x, p, w) => this.bridge.contact(x, p, w, c.broken, c.n, r, L);
  }

  get held() { return this.chain.held >= 0; }

  step(h: number) {
    if (this.isCord) { this.tick(h); this.shown = this.force; this.work = this.chain.substeps; return; }
    // (from when the rope is nearly straight: its catch must not begin with a long step)
    const c = this.chain, o = 3 * this.e, d = Math.hypot(c.x[o] - c.x[0], c.x[o + 1] - c.x[1], c.x[o + 2] - c.x[2]);
    const taut = c.brokeAt < 0 && d > 0.93 * BUNGEE.length, n = Math.max(1, Math.round((taut ? (this.t < this.caught + 0.6 ? this.fine : this.late) : c.brokeAt < 0 ? 8 : 1) * h * 60));
    if (taut && this.t > BUNGEE.push + 1 && this.caught === Infinity) this.caught = this.t;
    c.substeps = c.brokeAt < 0 ? this.fineSub : Math.max(4, Math.round(24 * h * 60));
    let top = 0, sum = 0;
    for (let i = 0; i < n; i++) { this.tick(h / n); top = Math.max(top, this.force); sum += this.force; }
    this.shown = this.t < this.caught + 0.6 ? top : sum / n;
    this.work = n * c.substeps;
  }

  private tick(h: number) {
    const c = this.chain, o = 3 * this.e, { x, v } = c, { body } = this;
    this.bridge.prepare(x, v, c.n, this.r, h);
    // (the feet leave from the platform: the body meets the bridge only once it is clear of it)
    if (this.t > BUNGEE.push + 0.6) body.solids = this.bridge;
    if (c.held >= 0 && this.t >= BUNGEE.push - 1e-9) {
      c.release();
      body.leap();
      v[o] = v[o + 1] = v[o + 2] = 0;
    }
    if (c.held >= 0) {
      c.step(h);
      this.t += h;
      body.stand(Math.min(this.t, BUNGEE.push));
      this.force = 0;
    } else {
      const v0 = [v[o], v[o + 1], v[o + 2]], T = c.tension[this.e - 1];
      const d = [x[o - 3] - x[o], x[o - 2] - x[o + 1], x[o - 1] - x[o + 2]], l = Math.hypot(d[0], d[1], d[2]);
      // friction inside the cord, against stretching and shortening, after the first turn
      if (!this.turned && this.t > BUNGEE.push + 1 && v[o + 1] > 0) this.turned = true;
      let fric = 0;
      if (this.isCord && T > 0 && this.turned) fric = CORD_FRICTION * T * Math.tanh(-(v0[0] * d[0] + v0[1] * d[1] + v0[2] * d[2]) / (0.3 * l));
      c.step(h);
      this.t += h;
      // The cord's force on the ring, from the speed it gave the chain's end (the body's mass there).
      // Once the cord has broken, the piece left on the ankles only follows the body: its own weight
      // (1-2 kg per metre) is left out, and its short stiff end cannot shake the light ring.
      const M = c.mass[this.e], cut = c.brokeAt >= 0;
      const f = [0, 1, 2].map((a) => (cut ? 0 : this.cords * ((M * (v[o + a] - v0[a] + (a === 1 ? G * h : 0))) / h + (fric * d[a]) / l)));
      this.force = Math.hypot(f[0], f[1], f[2]);
      this.peak = Math.max(this.peak, this.force);
      body.step(h, f, this.force / (this.kg * G));
      for (let a = 0; a < 3; a++) { x[o + a] = body.x[3 * NB + a]; v[o + a] = body.v[3 * NB + a]; }
      if (body.wet && this.wet < 0) this.wet = this.t;
    }
    if (c.brokeAt < 0) for (let k = 0; k < this.e; k++) if (c.epsMax[k] > this.emax) this.emax = c.epsMax[k];
  }

  /** Brakes the motion (about critical for the bounce, whose period is ~5 s); the body's speed, m/s. */
  calm(h: number) {
    const f = Math.exp(-2.5 * h), { v, w } = this.body;
    for (const q of [this.chain.v, v, w]) for (let i = 0; i < q.length; i++) q[i] *= f;
    return Math.hypot(v[0], v[1], v[2]);
  }

  /** Load on the jumper in g. */
  get g() { return this.force / (this.kg * G); }
}
