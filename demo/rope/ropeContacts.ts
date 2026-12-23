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

// The weights against each other and against the other ropes: the box (centre, half side) of node j of B
// against node i of A, which is a rope node or A's own weight. They part through the face they are least
// deep behind (Chain.pushOut), each by its share of the inverse masses, so what one gains in momentum
// the other loses. As walls (each kept out of the other's box, which felt nothing), a 30 kg weight set
// down on its neighbour by a 600 N hand broke it (15-24 kN), and the box of a weight pulled on past its
// neighbour stretched the neighbour's rope with no end (14 kN polyester, 55 kN steel).
// Two boxes part in full, an old overlap without a velocity (open). A rope node, as between
// ropes, comes no deeper than it was at the start of the substep, and an old overlap opens slowly: opened
// at once, the box would be a wall for the rope again. The corrections go to selfD, with those of
// the ropes' contacts, all from the same positions.
function boxContact(A: Chain, i: number, B: Chain, h: number, open: boolean) {
  const j = B.boxNode, a = 3 * i, b = 3 * j, box = i === A.boxNode, W = A.w[i] + B.w[j];
  const E = B.nodeR[j] + (box ? A.nodeR[i] : A.radius);
  const rx = A.x[a] - B.x[b], rz = A.x[a + 2] - B.x[b + 2], drop = B.boxDrop(j) - A.boxDrop(i), ry = A.x[a + 1] - B.x[b + 1] + drop;
  const px = E - Math.abs(rx), py = E - Math.abs(ry), pz = E - Math.abs(rz);
  if (px <= 0 || py <= 0 || pz <= 0 || W === 0) return;
  const k = px < py && px <= pz ? 0 : pz < py ? 2 : 1, dep = k === 0 ? px : k === 1 ? py : pz;
  const sg = (k === 0 ? rx : k === 1 ? ry : rz) >= 0 ? 1 : -1;
  let pen = dep;
  if (!box) {
    const sep = E - dep;
    const sep0 = open ? sep + Math.max(SELF_OPEN * h, SELF_BACK * dep) : sg * (A.p[a + k] - B.p[b + k] + (k === 1 ? drop : 0));
    pen = Math.min(E, sep0) - sep;
    if (pen <= 0) return;
  }
  const c = [0, 0, 0];
  c[k] = sg * pen;
  if (!open) {   // friction: the substep's motion across the face, cut by mu x depth
    const t = [0, 1, 2].map((m) => (m === k ? 0 : A.x[a + m] - A.p[a + m] - B.x[b + m] + B.p[b + m]));
    const l = Math.hypot(t[0], t[1], t[2]);
    if (l > 1e-12) { const f = Math.min(1, BOX_FRICTION * pen / l); for (let m = 0; m < 3; m++) c[m] -= t[m] * f; }
  }
  for (let m = 0; m < 3; m++) { A.selfD[a + m] += c[m] * A.w[i] / W; B.selfD[b + m] -= c[m] * B.w[j] / W; }
  A.touched = B.touched = true;
}

function boxContacts(chains: Chain[], h: number, open: boolean) {
  for (const B of chains) {
    if (B.boxNode < 0) continue;
    for (const A of chains) {
      if (A === B) continue;
      // (two boxes are one contact: taken once)
      for (let i = 0; i < A.n; i++) if (i !== A.boxNode || chains.indexOf(A) < chains.indexOf(B)) boxContact(A, i, B, h, open);
    }
  }
}

function contacts(chains: Chain[], pairs: number[], h: number, open = false) {
  for (const c of chains) c.selfContacts(h, open);
  for (let k = 0; k < pairs.length; k += 4) {
    const A = chains[pairs[k]], B = chains[pairs[k + 2]];
    pairContact(A, pairs[k + 1], B, pairs[k + 3], ropeGap(A, B), h, open);
  }
  if (chains[0].boxesPaired) boxContacts(chains, h, open);
  for (const c of chains) c.applyContacts();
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
