// The jump as the worker hands it over: one frame per physics step (1/60 s, finer round a break), and the player that shows it at
// any time between the steps (cubic through the four nearest), so camera, jumper and cord move
// evenly whatever the screen's rate, and in slow motion too.
import { NB } from './ragdoll';

export const FRAME_HZ = 60;
export const BLOCK = 6;                // frames per message
export const LEAD = 8 * FRAME_HZ;      // frames made ahead of the picture at most
export const HEAD = 9;                 // t, force, emax, brokeAt, held, wet, weakest segment, its load / strength, peak force
export const BODY = 6 + 4 * NB;        // pelvis part's centre, centre of mass, the parts' quaternions
export const stride = (n: number) => HEAD + 3 * n + (n - 1) + BODY;

export class Jump {
  readonly x: Float64Array;            // node positions at the time shown
  readonly broken: Uint8Array;
  readonly body = new Float64Array(BODY);
  t = 0; force = 0; emax = 0; brokeAt = -1; held = true;
  wet = -1;                            // s, when the jumper's head met the water (-1: dry)
  weak = 0; ratio = 0; peak = 0;
  breakT = Infinity; breakK = -1;      // the break, known some seconds before it is shown
  at = 0;                              // the time shown, in frames
  made = 0;                            // frames received
  stalls = 0;                          // pictures that had to wait for the physics
  private readonly blocks = new Map<number, Float32Array>();

  /** first: frames to have before the jump is shown. */
  constructor(readonly id: number, readonly n: number, private readonly first = 2 * BLOCK) {
    this.x = new Float64Array(3 * n);
    this.broken = new Uint8Array(n - 1);
  }

  add(first: number, count: number, data: Float32Array) {
    this.blocks.set(first / BLOCK, data);
    this.made = first + count;
    if (this.breakK < 0) for (let i = 0, S = stride(this.n); i < count; i++) if (data[i * S + 3] >= 0) { this.breakT = data[i * S]; this.breakK = data[i * S + 3]; break; }
  }

  get ready() { return this.made >= this.first; }

  /** Moves the picture on by s seconds of the jump; returns the time it really moved. */
  advance(s: number) {
    const last = this.made - 3, from = this.time(this.at);
    let i = Math.floor(this.at);
    while (i < last && this.time(i + 1) <= from + s) i++;
    if (i >= last) { if (this.time(last) < from + s - 1e-6) this.stalls++; this.at = Math.max(this.at, last); }
    else { const a = this.time(i); this.at = Math.max(this.at, i + (from + s - a) / (this.time(i + 1) - a)); }
    this.read();
    const old = Math.floor(this.at / BLOCK) - 2;
    for (const k of this.blocks.keys()) { if (k < old) this.blocks.delete(k); else break; }
    return this.time(this.at) - from;
  }

  /** s of the jump at frame number i (may lie between two frames). */
  private time(i: number) {
    const k = Math.floor(i), f = i - k, [a, oa] = this.frame(k);
    if (f === 0) return a[oa];
    const [b, ob] = this.frame(k + 1);
    return a[oa] + (b[ob] - a[oa]) * f;
  }

  private frame(i: number): [Float32Array, number] {
    const j = Math.max(i, 0), b = this.blocks.get(Math.floor(j / BLOCK))!;
    return [b, (j % BLOCK) * stride(this.n)];
  }

  read() {
    const i = Math.floor(this.at), f = this.at - i, N = 3 * this.n;
    const [a, oa] = this.frame(i - 1), [b, ob] = this.frame(i), [c, oc] = this.frame(i + 1), [d, od] = this.frame(i + 2);
    // cubic Hermite weights with the slopes over the neighbours (Catmull-Rom when evenly spaced)
    const D = c[oc] - b[ob], g0 = i > 0 ? D / (c[oc] - a[oa]) : 0, g1 = D / (d[od] - b[ob]), f2 = f * f, f3 = f2 * f;
    const h1 = (f3 - 2 * f2 + f) * g0, h3 = (f3 - f2) * g1;
    const wa = -h1, wb = 2 * f3 - 3 * f2 + 1 - h3, wc = 3 * f2 - 2 * f3 + h1, wd = h3;
    for (let k = 0; k < N; k++) this.x[k] = wa * a[oa + HEAD + k] + wb * b[ob + HEAD + k] + wc * c[oc + HEAD + k] + wd * d[od + HEAD + k];
    for (let k = 0; k < this.n - 1; k++) this.broken[k] = b[ob + HEAD + N + k];
    const B = HEAD + N + this.n - 1;
    for (let k = 0; k < BODY; k++) this.body[k] = wa * a[oa + B + k] + wb * b[ob + B + k] + wc * c[oc + B + k] + wd * d[od + B + k];
    this.t = b[ob] + (c[oc] - b[ob]) * f;
    this.force = b[ob + 1] + (c[oc + 1] - b[ob + 1]) * f;
    this.emax = b[ob + 2]; this.brokeAt = b[ob + 3]; this.held = b[ob + 4] > 0; this.wet = b[ob + 5]; this.weak = b[ob + 6]; this.ratio = b[ob + 7]; this.peak = b[ob + 8];
  }
}
