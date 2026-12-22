// The jump as the worker hands it over: one frame per physics step, and the player that shows it at
// any time between the steps (cubic through the four nearest), so camera, jumper and cord move
// evenly whatever the screen's rate, and in slow motion too.
import { NB } from './ragdoll';

export const FRAME_HZ = 60;
export const BLOCK = 6;                // frames per message
export const LEAD = 8 * FRAME_HZ;      // frames made ahead of the picture at most
const HEAD = 6;                        // t, force, emax, brokeAt, held, wet
export const BODY = 6 + 4 * NB;        // pelvis part's centre, centre of mass, the parts' quaternions
export const stride = (n: number) => HEAD + 3 * n + (n - 1) + BODY;

export class Jump {
  readonly x: Float64Array;            // node positions at the time shown
  readonly broken: Uint8Array;
  readonly body = new Float64Array(BODY);
  t = 0; force = 0; emax = 0; brokeAt = -1; held = true;
  wet = -1;                            // s, when the jumper's head met the water (-1: dry)
  at = 0;                              // the time shown, in frames
  made = 0;                            // frames received
  stalls = 0;                          // pictures that had to wait for the physics
  private readonly blocks = new Map<number, Float32Array>();

  constructor(readonly id: number, readonly n: number) {
    this.x = new Float64Array(3 * n);
    this.broken = new Uint8Array(n - 1);
  }

  add(first: number, count: number, data: Float32Array) {
    this.blocks.set(first / BLOCK, data);
    this.made = first + count;
  }

  get ready() { return this.made >= 2 * BLOCK; }

  /** Moves the picture on by `frames`; returns the time it really moved (s of the jump). */
  advance(frames: number) {
    const last = this.made - 3, to = Math.min(this.at + frames, last);
    if (to < this.at + frames - 1e-6) this.stalls++;
    const d = Math.max(to - this.at, 0);
    this.at += d;
    this.read();
    const old = Math.floor(this.at / BLOCK) - 2;
    for (const k of this.blocks.keys()) { if (k < old) this.blocks.delete(k); else break; }
    return d / FRAME_HZ;
  }

  private frame(i: number): [Float32Array, number] {
    const j = Math.max(i, 0), b = this.blocks.get(Math.floor(j / BLOCK))!;
    return [b, (j % BLOCK) * stride(this.n)];
  }

  read() {
    const i = Math.floor(this.at), f = this.at - i, N = 3 * this.n;
    const [a, oa] = this.frame(i - 1), [b, ob] = this.frame(i), [c, oc] = this.frame(i + 1), [d, od] = this.frame(i + 2);
    // Catmull-Rom weights
    const wa = 0.5 * f * (f * (2 - f) - 1), wb = 0.5 * (f * f * (3 * f - 5) + 2), wc = 0.5 * f * (f * (4 - 3 * f) + 1), wd = 0.5 * f * f * (f - 1);
    for (let k = 0; k < N; k++) this.x[k] = wa * a[oa + HEAD + k] + wb * b[ob + HEAD + k] + wc * c[oc + HEAD + k] + wd * d[od + HEAD + k];
    for (let k = 0; k < this.n - 1; k++) this.broken[k] = b[ob + HEAD + N + k];
    const B = HEAD + N + this.n - 1;
    for (let k = 0; k < BODY; k++) this.body[k] = wa * a[oa + B + k] + wb * b[ob + B + k] + wc * c[oc + B + k] + wd * d[od + B + k];
    this.t = b[ob] + (c[oc] - b[ob]) * f;
    this.force = b[ob + 1] + (c[oc + 1] - b[ob + 1]) * f;
    this.emax = b[ob + 2]; this.brokeAt = b[ob + 3]; this.held = b[ob + 4] > 0; this.wet = b[ob + 5];
  }
}
