// Contact between different ropes. The ropes of a scene go through every constraint pass together, and
// two segments of different ropes touch exactly as two segments of one rope do (pairContact in
// chain.ts): all contacts of a pass, within ropes and between them, are taken from the same
// positions and applied together, so the order of the ropes does not matter. A rope with nothing
// near moves exactly as it would alone. (Parting the ropes only after each substep was not enough: a
// loaded rope took the correction back in its next solve, and a rope pulled against it by hand
// went through.)
//
// Not covered: two ropes wrapped round the same bar are compared by their chords.
import { type Chain, pairContact, SELF_BACK, SELF_OPEN } from './chain';

/** Distance the centre lines of two ropes keep: half of what each keeps from itself. */
export const ropeGap = (a: Chain, b: Chain) => 0.5 * (a.selfGap + b.selfGap);

const MOTION = 0.01;   // m a segment may move in a substep and still be found (as Chain.findPairs)

/** Segment pairs of different ropes that may touch in this substep: rope, segment, rope, segment. */
export function pairsBetween(chains: Chain[]) {
  const out: number[] = [], box = chains.map(bounds);
  for (let a = 0; a < chains.length; a++) for (let b = a + 1; b < chains.length; b++) {
    const A = chains[a], B = chains[b], g = ropeGap(A, B) + MOTION, bb = box[b];
    if (A.selfGap <= 0 || B.selfGap <= 0) continue;
    if ([0, 1, 2].some((d) => box[a][d] - g > bb[3 + d] || bb[d] - g > box[a][3 + d])) continue;
    for (let i = 0; i < A.n - 1; i++) {
      const p = 3 * i, x = A.x, y = B.x;
      if (A.broken[i]) continue;
      if (Math.max(x[p], x[p + 3]) + g < bb[0] || Math.min(x[p], x[p + 3]) - g > bb[3]
        || Math.max(x[p + 1], x[p + 4]) + g < bb[1] || Math.min(x[p + 1], x[p + 4]) - g > bb[4]
        || Math.max(x[p + 2], x[p + 5]) + g < bb[2] || Math.min(x[p + 2], x[p + 5]) - g > bb[5]) continue;
      const la = A.segLen[i] + 2 * g;
      for (let j = 0; j < B.n - 1; j++) {
        const q = 3 * j, r = la + B.segLen[j];
        const dx = y[q] + y[q + 3] - x[p] - x[p + 3], dy = y[q + 1] + y[q + 4] - x[p + 1] - x[p + 4], dz = y[q + 2] + y[q + 5] - x[p + 2] - x[p + 5];
        if (dx * dx + dy * dy + dz * dz <= r * r && !B.broken[j]) out.push(a, i, b, j);
      }
    }
  }
  return out;
}

function bounds(c: Chain) {
  const b = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
  for (let i = 0; i < 3 * c.n; i++) { const d = i % 3; if (c.x[i] < b[d]) b[d] = c.x[i]; if (c.x[i] > b[3 + d]) b[3 + d] = c.x[i]; }
  return b;
}

const BOX_FRICTION = 0.6;   // as Chain.groundFriction

// The weights of different ropes against each other: two boxes part through the face they are least
// deep behind, each by its share of the inverse masses, so what one gains in momentum the other loses.
// (Each used to keep out of the other's box as out of a wall: a 30 kg weight set down on its neighbour
// by a 600 N hand drove it down whatever its rope said, 15-24 kN, and the rope broke.) All corrections
// are taken from the same positions. open: old overlaps are parted without a velocity, no friction.
function boxPairs(chains: Chain[], open = false) {
  const has = chains.filter((c) => c.boxNode >= 0);
  if (has.length < 2) return;
  const d = has.map(() => [0, 0, 0]);
  for (let a = 0; a < has.length; a++) for (let b = a + 1; b < has.length; b++) {
    const A = has[a], B = has[b], i = A.boxNode, j = B.boxNode, oa = 3 * i, ob = 3 * j;
    const wa = A.w[i], wb = B.w[j], W = wa + wb;
    if (W === 0) continue;
    const E = A.nodeR[i] + B.nodeR[j];
    const r = [A.x[oa] - B.x[ob], A.x[oa + 1] - A.boxDrop(i) - B.x[ob + 1] + B.boxDrop(j), A.x[oa + 2] - B.x[ob + 2]];
    const p = r.map((v) => E - Math.abs(v));
    if (p[0] <= 0 || p[1] <= 0 || p[2] <= 0) continue;
    const k = p[0] < p[1] && p[0] <= p[2] ? 0 : p[2] < p[1] ? 2 : 1;   // as Chain.pushOut
    const c = [0, 0, 0];
    c[k] = r[k] >= 0 ? p[k] : -p[k];
    if (!open) slip(A, oa, B, ob, k, p[k], c);
    for (let m = 0; m < 3; m++) { d[a][m] += c[m] * wa / W; d[b][m] -= c[m] * wb / W; }
  }
  has.forEach((c, a) => { for (let m = 0; m < 3; m++) c.x[3 * c.boxNode + m] += d[a][m]; });
}

// The nodes of a rope against another rope's box, both ways: the rope pushes the box back. (As a wall the
// box of a hand-held weight, pulled on past its neighbour, stretched the neighbour's rope with no
// end: 14 kN polyester, 55 kN steel from a 600 N hand.) As between ropes, a node comes no deeper than it
// was at the start of the substep, and an old overlap opens slowly: opened at once it would be a wall again.
function boxRopes(chains: Chain[], h: number, open = false) {
  for (const B of chains) {
    const j = B.boxNode, ob = 3 * j;
    if (j < 0) continue;
    const drop = B.boxDrop(j), wb = B.w[j], d = [0, 0, 0];
    for (const A of chains) {
      if (A === B) continue;
      const E = B.nodeR[j] + A.radius;
      for (let i = 0; i < A.n; i++) {
        const o = 3 * i, W = A.w[i] + wb;
        if (i === A.boxNode || W === 0 || Math.abs(A.x[o] - B.x[ob]) >= E || Math.abs(A.x[o + 2] - B.x[ob + 2]) >= E) continue;
        const r = [A.x[o] - B.x[ob], A.x[o + 1] - B.x[ob + 1] + drop, A.x[o + 2] - B.x[ob + 2]];
        const p = r.map((v) => E - Math.abs(v));
        if (p[0] <= 0 || p[1] <= 0 || p[2] <= 0) continue;
        const k = p[0] < p[1] && p[0] <= p[2] ? 0 : p[2] < p[1] ? 2 : 1, sg = r[k] >= 0 ? 1 : -1, sep = E - p[k];
        const sep0 = open ? sep + Math.max(SELF_OPEN * h, SELF_BACK * (E - sep)) : sg * (A.p[o + k] - B.p[ob + k] + (k === 1 ? drop : 0));
        const pen = Math.min(E, sep0) - sep;
        if (pen <= 0) continue;
        const c = [0, 0, 0];
        c[k] = sg * pen;
        if (!open) slip(A, o, B, ob, k, pen, c);
        for (let m = 0; m < 3; m++) { A.x[o + m] += c[m] * A.w[i] / W; d[m] -= c[m] * wb / W; }
      }
    }
    for (let m = 0; m < 3; m++) B.x[ob + m] += d[m];
  }
}

// friction: the substep's motion of node a against node b across the axis k, cut by mu x depth
function slip(A: Chain, a: number, B: Chain, b: number, k: number, pen: number, c: number[]) {
  const t = [0, 1, 2].map((m) => (m === k ? 0 : A.x[a + m] - A.p[a + m] - B.x[b + m] + B.p[b + m]));
  const l = Math.hypot(t[0], t[1], t[2]);
  if (l < 1e-12) return;
  const f = Math.min(1, BOX_FRICTION * pen / l);
  for (let m = 0; m < 3; m++) c[m] -= t[m] * f;
}

function contacts(chains: Chain[], pairs: number[], h: number, open = false) {
  for (const c of chains) c.selfContacts(h, open);
  for (let k = 0; k < pairs.length; k += 4) {
    const A = chains[pairs[k]], B = chains[pairs[k + 2]];
    pairContact(A, pairs[k + 1], B, pairs[k + 3], ropeGap(A, B), h, open);
  }
  for (const c of chains) c.applyContacts();
  if (chains[0].boxesPaired) { boxPairs(chains, open); boxRopes(chains, h, open); }
}

/** Steps the ropes of a scene together by dt, with contact between them. */
export function stepTogether(chains: Chain[], dt: number, paired = true) {
  const S = chains[0].substeps, I = chains[0].iterations, h = dt / S;
  if (chains.length < 2 || chains.some((c) => c.substeps !== S || c.iterations !== I)) { for (const c of chains) { c.boxesPaired = false; c.step(dt); } return; }
  for (const c of chains) { c.boxesPaired = paired; if (paired) c.obstacles = []; c.beginStep(); }
  let pairs = pairsBetween(chains);
  for (let s = 0; s < S; s++) {
    for (const c of chains) c.open(h);
    contacts(chains, pairs, h, true);
    for (const c of chains) c.predict(h, s, S);
    pairs = pairsBetween(chains);
    for (let it = 0; it < I; it++) {
      for (const c of chains) c.relax(h, it);
      contacts(chains, pairs, h);
      for (const c of chains) c.solve(h, it);
    }
    for (const c of chains) c.finish(h);
  }
  for (const c of chains) c.endStep();
}
