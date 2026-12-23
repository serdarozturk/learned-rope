// One hanging weight pushed into its neighbour by hand (the "Four ropes" scene): the peak tension of
// both ropes. The hand pulls with 600 N at most.
//   node bundle.mjs [material] [kg] [modes]
// Modes, how the two boxes see each other:
//   frame  each keeps out of the other's box where it was at the start of the frame (Chain.obstacles)
//   lag    the same, two frames old (what the GPU scene reads back)
//   pair   boxes and ropes push each other with their masses in every pass (ropeContacts.ts)
// Per mode: push speed and height offset, peak kN of the pushed and the held rope, fastest box, deepest
// overlap of the boxes at the end of a frame (mm).
import { readFile } from 'node:fs/promises';
import { Chain } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';
import { stepTogether } from '../demo/rope/ropeContacts';

const mats = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
const mat = mats.find((m) => m.key.includes(process.argv[2] ?? 'polyester'))!;
const kg = Number(process.argv[3] ?? 30), modes = (process.argv[4] ?? 'frame,lag,pair').split(',');
const N = 61, L = 2, Y = 3.2, DX = 0.8, SUB = Number(process.env.SUB ?? 0);
const line = (x0: number) => Array.from({ length: N }, (_, i) => [x0, Y - i * L / (N - 1), 0]);

for (const mode of modes) for (const speed of [1, 3, 8]) for (const up of [-0.1, 0, 0.1, 0.3]) {
  const ropes = [0, 1].map((j) => { const c = new Chain(mat, line(j * DX), j + 1); c.pin(0); c.hang(N - 1, kg); c.selfGap = 2 * Math.max(mat.diameter, 0.006); if (SUB) c.substeps = SUB; return c; });
  const [A, B] = ropes, h = 1 / 60, o = 3 * (N - 1);
  const at = (c: Chain) => [c.x[o], c.x[o + 1] - c.boxDrop(N - 1), c.x[o + 2], c.nodeR[N - 1]];
  const past: number[][][] = [];
  let t = 0, fast = 0, deep = 0, still = 0;
  for (let f = 0; f < 240; f++, t += h) {
    if (f === 60) { still = A.tension[N - 2]; A.peak = B.peak = 0; A.grab(N - 1); }
    if (f >= 60) {   // the hand goes 1.2 m sideways at the given speed, up by `up` on the way, and back again
      const s = (t - 1) * speed, d = Math.min(1.2, s);
      A.heldTarget = [d, Y - L + up * Math.min(1, s / 0.4), 0];
    }
    past.push(ropes.map(at));
    const seen = past[Math.max(0, past.length - 1 - (mode === 'lag' ? 2 : 0))];
    A.obstacles = seen[1].slice(); B.obstacles = seen[0].slice();
    stepTogether(ropes, h, mode === 'pair');
    const a = at(A), b = at(B);
    deep = Math.max(deep, Math.min(...[0, 1, 2].map((d) => a[3] + b[3] - Math.abs(a[d] - b[d]))));
    for (const c of ropes) fast = Math.max(fast, Math.hypot(c.v[o], c.v[o + 1], c.v[o + 2]));
  }
  console.log(`${mode.padEnd(5)} ${speed} m/s up ${up.toFixed(1).padStart(4)}: held ${(A.peak / 1e3).toFixed(2)} pushed ${(B.peak / 1e3).toFixed(2)} kN (still ${(still / 1e3).toFixed(2)})  fastest box ${fast.toFixed(1)} m/s  overlap ${(deep * 1e3).toFixed(0)} mm${ropes.some((c) => c.brokeAt >= 0) ? ' BROKE' : ''}`);
}
