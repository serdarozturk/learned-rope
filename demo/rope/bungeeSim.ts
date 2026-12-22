// The bungee jump's physics, without drawing: run ahead of the picture in a worker
// (demo/bungee/worker.ts) and by the CPU check (tools/bungee_scene.ts).
//
// What it adds to the chain (sources and checks: docs/notes.md, "Bungee jump"):
//  * Air drag of a body, quadratic, instead of the chain's general velocity drag. That drag
//    (0.3 /s, a stand-in for rope damping) held a falling jumper back by 0.5 g at 17 m/s, three to
//    four times real air drag, and killed the bounces.
//  * The cord's loss per bounce after the first. The learned law loses 32 % on the first stretch and
//    almost nothing on a repeated full cycle, where the fibre model it was trained on loses 17 %.
//  * The sheath lock past the trained range, up to the break (lockedCord). NOT learned.
import { Chain, G } from './chain';
import type { SegmentLaw } from './learned';
import type { RopeMaterial } from './materials';
import { BUNGEE, bungeeStart, leapPath, rigBungee } from './bungeeShape';

const RHO = 1.2;                       // kg/m3
/** Drag area Cd A of a falling body (m2): ~0.45 for 75 kg head first with the arms spread, growing
 *  with the body's frontal area (weight^(2/3)). Estimated from skydivers' terminal speeds (~0.7 flat
 *  on the belly at 55 m/s, ~0.25 head down with the arms in), not measured on a jump. */
export const dragArea = (kg: number) => 0.45 * (kg / 75) ** (2 / 3);
const HANG = 2.04;                     // m, the cord's ring to the crown of a body hanging from it
/** Share of the cord force that friction inside the cord adds while it stretches and takes away while
 *  it shortens; a full cycle loses 1 - (1 - a) / (1 + a) = 17 %. */
export const CORD_FRICTION = 0.093;

// Past the trained range: load carried by the locking sheath on top of the rubber (N per cord), from
// the fibre-level pulls of the 8 mm cord (4 to 32 iterations agree within ~3 % up to 175 %, the
// sections' mean of 8 and 16 iterations above that), then straight on to the maker's break load
// (Robline 8 mm: 1.11 kN). The fibre model does not give the break: its pulls broke at the clamp.
const RUBBER_SLOPE = 45;               // N per unit strain: 140 % -> 160 % of the pulls
const BREAK_LOAD = 1110;
const LOCK: [number, number][] = [[1.6, 0], [1.7, 7], [1.75, 62], [1.8, 172], [1.85, 308], [2.13, 1013]];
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
  turned = false;                      // past the lowest point of the first fall
  emax = 0;
  wet = -1;                            // s, when the head met the water after a break (-1: dry)
  private readonly e: number;

  constructor(readonly mat: RopeMaterial, readonly kg: number, readonly cords: number, seed: number) {
    const c = this.chain = new Chain(mat, bungeeStart(), seed);
    this.e = c.n - 1;
    rigBungee(c, kg, cords);
    c.drag = 0;
    // The one cord stands for the whole bundle, where the cords' scatter averages out: its weakest
    // segment breaks at the mean break load. (With one cord's own random strength, 10 cords broke
    // under anything from 60 to 110 kg.) Where it breaks stays random.
    let weak = Infinity;
    for (const f of c.strength) weak = Math.min(weak, f);
    for (let k = 0; k < c.strength.length; k++) c.strength[k] *= mat.mbl / weak;
    c.grab(this.e);
  }

  get held() { return this.chain.held >= 0; }

  step(h: number) {
    const c = this.chain, o = 3 * this.e, { x, v } = c;
    if (c.held >= 0) {
      if (this.t < BUNGEE.push) c.heldTarget = leapPath(this.t + h);
      else {
        // the take-off speed is set, not left to the hand: its path ends inside the last held step,
        // so the body was let go at 80 % of the speed at 60 Hz and at 30 % at 240 Hz
        c.release();
        v[o] = BUNGEE.leap[0]; v[o + 1] = BUNGEE.leap[1]; v[o + 2] = 0;
      }
    }
    let fric = 0;
    if (c.held < 0) {
      // air drag on the body (implicit in the speed) and the friction inside the cord
      const s = Math.hypot(v[o], v[o + 1], v[o + 2]);
      const k = 1 / (1 + (0.5 * RHO * dragArea(this.kg) * s * h) / this.kg);
      for (let i = 0; i < 3; i++) v[o + i] *= k;
      // in the river: water drag and buoyancy (a body about floats) on the part under water
      const deep = Math.min(Math.max((HANG - x[o + 1]) / HANG, 0), 1);
      if (deep > 0) {
        if (this.wet < 0) this.wet = this.t;
        const kw = 1 / (1 + ((0.5 * 1000 * 0.12 * s) / this.kg + 1.0) * deep * h);
        for (let i = 0; i < 3; i++) v[o + i] *= kw;
        v[o + 1] += G * deep * h;
      }
      const T = c.tension[this.e - 1];
      if (v[o + 1] > 0 && this.t > BUNGEE.push + 1) this.turned = true;
      if (T > 0 && this.turned) {
        const d = [x[o - 3] - x[o], x[o - 2] - x[o + 1], x[o - 1] - x[o + 2]], l = Math.hypot(d[0], d[1], d[2]);
        const rate = -(v[o] * d[0] + v[o + 1] * d[1] + v[o + 2] * d[2]) / l;     // > 0: stretching
        fric = CORD_FRICTION * T * Math.tanh(rate / 0.3);
        for (let i = 0; i < 3; i++) v[o + i] += ((d[i] / l) * fric * this.cords * h) / this.kg;
      }
    }
    c.step(h);
    this.t += h;
    this.force = c.held >= 0 ? 0 : Math.max(0, c.tension[this.e - 1] + fric) * this.cords;
    for (let k = 0; k < this.e; k++) if (c.epsMax[k] > this.emax) this.emax = c.epsMax[k];
  }

  /** Load on the jumper in g. */
  get g() { return this.force / (this.kg * G); }
}
