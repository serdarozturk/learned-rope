// Contact of a chain and of a body's limbs with fixed boxes in any direction (the bungee's bridge:
// girders, arch ribs, lacing, deck). A rope segment meets a box as a whole, not only with its
// nodes: a stretched bungee's nodes are half a metre apart, the bridge's braces 12 cm thick.
//
// Position-based like the chain's other contacts: the deepest point of the segment is moved out
// along the box's normal, shared between its two nodes, with Coulomb friction on the substep's motion.

/** A box beam: from a to b, width w (sideways), height h (along up). a, b, w, h, up = 11 numbers. */
export type Beam = number[];

export class Solids {
  readonly count: number;
  mu = 0.3;                                // braided sheath on painted steel
  touched = 0; deepest = 0;                // contacts since the last reset(), deepest one (m)
  private readonly c: Float64Array; private readonly u: Float64Array; private readonly h: Float64Array;
  private readonly lo: Float64Array; private readonly hi: Float64Array;
  private readonly all = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  private near: number[][] = [];
  // the deepest point found by reach(): share of the way from P to Q, distance, outward normal
  t = 0; d = 0; readonly nrm = [0, 0, 0];

  constructor(beams: Beam[]) {
    const n = this.count = beams.length;
    this.c = new Float64Array(3 * n); this.u = new Float64Array(9 * n); this.h = new Float64Array(3 * n);
    this.lo = new Float64Array(3 * n); this.hi = new Float64Array(3 * n);
    beams.forEach((q, i) => {
      const d = [q[3] - q[0], q[4] - q[1], q[5] - q[2]], L = Math.hypot(d[0], d[1], d[2]);
      for (let a = 0; a < 3; a++) d[a] /= L;
      let s = cross(d, [q[8], q[9], q[10]]), l = Math.hypot(s[0], s[1], s[2]);
      if (l < 1e-6) { s = cross(d, Math.abs(d[0]) < 0.9 ? [1, 0, 0] : [0, 0, 1]); l = Math.hypot(s[0], s[1], s[2]); }
      s = s.map((e) => e / l);
      const v = cross(s, d), half = [L / 2, q[6] / 2, q[7] / 2];
      [d, s, v].forEach((ax, k) => { for (let a = 0; a < 3; a++) this.u[9 * i + 3 * k + a] = ax[a]; this.h[3 * i + k] = half[k]; });
      for (let a = 0; a < 3; a++) {
        const m = (q[a] + q[3 + a]) / 2, e = half[0] * Math.abs(d[a]) + half[1] * Math.abs(s[a]) + half[2] * Math.abs(v[a]);
        this.c[3 * i + a] = m; this.lo[3 * i + a] = m - e; this.hi[3 * i + a] = m + e;
        this.all[a] = Math.min(this.all[a], m - e); this.all[3 + a] = Math.max(this.all[3 + a], m + e);
      }
    });
  }

  reset() { this.touched = 0; this.deepest = 0; }

  /** Boxes within `pad` of the line P-Q. */
  around(P: ArrayLike<number>, p: number, Q: ArrayLike<number>, q: number, pad: number, out: number[]) {
    out.length = 0;
    const { lo, hi, all } = this;
    const x0 = Math.min(P[p], Q[q]) - pad, x1 = Math.max(P[p], Q[q]) + pad, y0 = Math.min(P[p + 1], Q[q + 1]) - pad, y1 = Math.max(P[p + 1], Q[q + 1]) + pad, z0 = Math.min(P[p + 2], Q[q + 2]) - pad, z1 = Math.max(P[p + 2], Q[q + 2]) + pad;
    if (y1 < all[1] || x1 < all[0] || x0 > all[3] || z1 < all[2] || z0 > all[5] || y0 > all[4]) return out;
    for (let i = 0, o = 0; i < this.count; i++, o += 3) {
      if (lo[o] < x1 && hi[o] > x0 && lo[o + 1] < y1 && hi[o + 1] > y0 && lo[o + 2] < z1 && hi[o + 2] > z0) out.push(i);
    }
    return out;
  }

  /** Before a step of dt: the boxes each segment can reach in it. */
  prepare(x: ArrayLike<number>, v: ArrayLike<number>, n: number, r: number, dt: number) {
    for (let k = 0; k < n - 1; k++) {
      const o = 3 * k, s = Math.max(Math.hypot(v[o], v[o + 1], v[o + 2]), Math.hypot(v[o + 3], v[o + 4], v[o + 5]));
      this.around(x, o, x, o + 3, r + 0.05 + 1.5 * s * dt, this.near[k] ??= []);
    }
  }

  /** Whether the line P-Q comes within r of box i; then t, d and nrm hold its deepest point. */
  reach(i: number, P: ArrayLike<number>, p: number, Q: ArrayLike<number>, q: number, r: number) {
    const { u } = this, c = 3 * i, o = 9 * i, hx = this.h[c], hy = this.h[c + 1], hz = this.h[c + 2];
    const px = P[p] - this.c[c], py = P[p + 1] - this.c[c + 1], pz = P[p + 2] - this.c[c + 2];
    const qx = Q[q] - P[p], qy = Q[q + 1] - P[p + 1], qz = Q[q + 2] - P[p + 2];
    const a0 = px * u[o] + py * u[o + 1] + pz * u[o + 2], b0 = px * u[o + 3] + py * u[o + 4] + pz * u[o + 5], c0 = px * u[o + 6] + py * u[o + 7] + pz * u[o + 8];
    const a1 = qx * u[o] + qy * u[o + 1] + qz * u[o + 2], b1 = qx * u[o + 3] + qy * u[o + 4] + qz * u[o + 5], c1 = qx * u[o + 6] + qy * u[o + 7] + qz * u[o + 8];
    const sd = (t: number) => {
      const x = Math.abs(a0 + a1 * t) - hx, y = Math.abs(b0 + b1 * t) - hy, z = Math.abs(c0 + c1 * t) - hz;
      return Math.hypot(Math.max(x, 0), Math.max(y, 0), Math.max(z, 0)) + Math.min(Math.max(x, y, z), 0);
    };
    // the distance changes by at most the length of the way
    const L = Math.hypot(qx, qy, qz);
    if ((sd(0) + sd(1) - L) / 2 > r) return false;
    // distance to a convex body is convex along a line: golden section
    let lo = 0, hi = 1, m1 = 1 - GOLD, m2 = GOLD, f1 = sd(m1), f2 = sd(m2);
    for (let it = 0; it < 14; it++) {
      if (f1 <= f2) { hi = m2; m2 = m1; f2 = f1; m1 = hi - GOLD * (hi - lo); f1 = sd(m1); }
      else { lo = m1; m1 = m2; f1 = f2; m2 = lo + GOLD * (hi - lo); f2 = sd(m2); }
    }
    let t = (lo + hi) / 2, d = sd(t);
    for (const e of [0, 1]) { const f = sd(e); if (f < d) { d = f; t = e; } }
    if (d >= r) return false;
    const a = a0 + a1 * t, b = b0 + b1 * t, g = c0 + c1 * t, x = Math.abs(a) - hx, y = Math.abs(b) - hy, z = Math.abs(g) - hz;
    let nx = 0, ny = 0, nz = 0;
    if (d > 1e-9) { nx = Math.max(x, 0) / d; ny = Math.max(y, 0) / d; nz = Math.max(z, 0) / d; }
    else if (x > y && x > z) nx = 1; else if (y > z) ny = 1; else nz = 1;
    if (a < 0) nx = -nx; if (b < 0) ny = -ny; if (g < 0) nz = -nz;
    for (let k = 0; k < 3; k++) this.nrm[k] = nx * u[o + k] + ny * u[o + 3 + k] + nz * u[o + 6 + k];
    this.t = t; this.d = d;
    return true;
  }

  /** Moves the chain's segments out of the boxes (within a substep; p: where it started). r: radius
   *  at rest length L; rubber keeps its volume, so a stretched segment is thinner. The last node (the
   *  jumper's ring) is not moved: a brush of the last piece with the platform's edge at take-off threw
   *  the jumper with 17 g. The body has contacts of its own, and the cord's tension reaches it. */
  contact(x: Float64Array, p: Float64Array, w: Float64Array, broken: ArrayLike<number>, n: number, r: number, L: number) {
    const N = this.nrm;
    for (let k = 0; k < n - 1; k++) {
      const near = this.near[k];
      if (!near || near.length === 0 || broken[k]) continue;
      const o = 3 * k, l = Math.hypot(x[o + 3] - x[o], x[o + 4] - x[o + 1], x[o + 5] - x[o + 2]), R = r / Math.sqrt(Math.max(l / L, 1));
      for (const i of near) {
        if (!this.reach(i, x, o, x, o + 3, R)) continue;
        const b = this.t, a = 1 - b, w1 = k === n - 2 ? 0 : w[k + 1], W = w[k] * a * a + w1 * b * b, pen = R - this.d;
        if (W <= 0 || (w1 === 0 && a < 0.3)) continue;
        this.touched++; if (-this.d > this.deepest) this.deepest = -this.d;
        const wa = (w[k] * a) / W, wb = (w1 * b) / W;
        let dn = 0;
        for (let e = 0; e < 3; e++) { x[o + e] += pen * wa * N[e]; x[o + 3 + e] += pen * wb * N[e]; }
        for (let e = 0; e < 3; e++) { S[e] = a * (x[o + e] - p[o + e]) + b * (x[o + 3 + e] - p[o + 3 + e]); dn += S[e] * N[e]; }
        for (let e = 0; e < 3; e++) S[e] -= dn * N[e];
        const s = Math.hypot(S[0], S[1], S[2]);
        if (s < 1e-12) continue;
        const f = Math.min(1, (this.mu * pen) / s);
        for (let e = 0; e < 3; e++) { x[o + e] -= f * wa * S[e]; x[o + 3 + e] -= f * wb * S[e]; }
      }
    }
  }
}
const GOLD = (Math.sqrt(5) - 1) / 2, S = [0, 0, 0];
const cross = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
