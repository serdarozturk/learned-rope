// Contact between different ropes. The ropes of a scene go through every constraint pass together, and
// two segments of different ropes touch exactly as two segments of one rope do (pairContact in
// chain.ts): all contacts of a pass, within ropes and between them, are taken from the same
// positions and applied together, so the order of the ropes does not matter. A rope with nothing
// near moves exactly as it would alone. (Parting the ropes only after each substep was not enough: a
// loaded rope took the correction back in its next solve, and a rope pulled against it by hand
// went through.)
//
// Not covered: two ropes wrapped round the same bar are compared by their chords.
import { type Chain, pairContact } from './chain';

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

function contacts(chains: Chain[], pairs: number[], h: number, open = false) {
  for (const c of chains) c.selfContacts(h, open);
  for (let k = 0; k < pairs.length; k += 4) {
    const A = chains[pairs[k]], B = chains[pairs[k + 2]];
    pairContact(A, pairs[k + 1], B, pairs[k + 3], ropeGap(A, B), h, open);
  }
  for (const c of chains) c.applyContacts();
}

/** Steps the ropes of a scene together by dt, with contact between them. */
export function stepTogether(chains: Chain[], dt: number) {
  const S = chains[0].substeps, I = chains[0].iterations, h = dt / S;
  if (chains.length < 2 || chains.some((c) => c.substeps !== S || c.iterations !== I)) { for (const c of chains) c.step(dt); return; }
  for (const c of chains) c.beginStep();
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
