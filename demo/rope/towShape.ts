import { weightSide } from './chain';

// Start shape of a tow: the rope tied to a hitch at (x0, HITCH_Y, z0), down to the ground, along
// it towards -x in a gentle S (the slack, `slack` m more rope than the straight way) and up over
// the front edge of a steel block of `kg` to the knot on its top face. n nodes from the hitch
// (node 0) to the knot (node n - 1), evenly spaced along the rope.
export const HITCH_Y = 0.5;

export function towShape(x0: number, L: number, slack: number, kg: number, r: number, n: number, z0 = 0) {
  const side = weightSide(kg);
  const l1 = HITCH_Y - r;                       // down from the hitch
  const ex = side / 2 + 0.05, ey = side;        // ground to knot: over the block's front edge
  const l3 = Math.hypot(ex, ey);
  const l2 = L - l1 - l3;                       // along the ground
  const d2 = l2 - slack;
  if (d2 <= 0.2) throw new Error(`towShape: rope ${L} m too short for ${slack} m slack`);
  // the ground run as two periods of a sine across the line, its amplitude set by the length
  const runLen = (A: number) => {
    let s = 0, px = 0, pz = 0;
    for (let i = 1; i <= 400; i++) {
      const u = i / 400, x = d2 * u, z = A * Math.sin(4 * Math.PI * u);
      s += Math.hypot(x - px, z - pz); px = x; pz = z;
    }
    return s;
  };
  let lo = 0, hi = l2;
  for (let it = 0; it < 60; it++) { const A = (lo + hi) / 2; if (runLen(A) < l2) lo = A; else hi = A; }
  const A = lo;
  const pts: number[][] = [[x0, HITCH_Y, z0], [x0, r, z0]];
  for (let i = 1; i <= 400; i++) {
    const u = i / 400;
    pts.push([x0 - d2 * u, r, z0 + A * Math.sin(4 * Math.PI * u)]);
  }
  const xk = x0 - d2 - ex;
  pts.push([xk, ey + r, z0]);
  // resample evenly by length
  const cum = [0];
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1], b = pts[i];
    cum.push(cum[i - 1] + Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]));
  }
  const total = cum[cum.length - 1];
  const out: number[][] = [];
  let j = 1;
  for (let i = 0; i < n; i++) {
    const s = (total * i) / (n - 1);
    while (j < cum.length - 1 && cum[j] < s) j++;
    const f = (s - cum[j - 1]) / Math.max(cum[j] - cum[j - 1], 1e-12);
    const a = pts[j - 1], b = pts[j];
    out.push([a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]);
  }
  return out;
}
