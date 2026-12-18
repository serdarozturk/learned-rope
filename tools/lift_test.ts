// A rope lying on the ground, one end lifted by the hand to 1.5 m and held: with bending the
// part that leaves the ground should curve up over a length of about (EI / w)^(1/3) (steel 5 mm:
// ~0.7 m), not turn at one node. Prints the largest turning angles, segment strains, rope length.
//   node /tmp/e_lift.mjs [material] [bend on: 1 / 0]
import { readFile } from 'node:fs/promises';
import { Chain } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';

const mats = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
const mat = mats.find((m) => m.key === (process.argv[2] ?? 'steel_learned'))!;
const N = 81, L = 2;
const c = new Chain(mat, Array.from({ length: N }, (_, i) => [-L / 2 + L * i / (N - 1), mat.diameter / 2 + 0.002, 0]), 1);
c.bendOn = (process.argv[3] ?? '1') === '1' && !!mat.bendM;
c.grab(N - 1);
const x0 = c.x[3 * (N - 1)];
const report = (tag: string) => {
  const ang: [number, number][] = [];
  for (let i = 1; i < N - 1; i++) {
    const o = 3 * i;
    const a = [0, 1, 2].map((d) => c.x[o + d] - c.x[o - 3 + d]), b = [0, 1, 2].map((d) => c.x[o + 3 + d] - c.x[o + d]);
    const cr = Math.hypot(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
    ang.push([i, Math.atan2(cr, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) * 180 / Math.PI]);
  }
  ang.sort((p, q) => q[1] - p[1]);
  let len = 0, minS = 1, maxS = -1;
  for (let k = 0; k < N - 1; k++) { const s = c.dist(k, k + 1) / c.L0[k] - 1; len += c.dist(k, k + 1); minS = Math.min(minS, s); maxS = Math.max(maxS, s); }
  const lifted = Array.from({ length: N }, (_, i) => i).filter((i) => c.x[3 * i + 1] > 0.01);
  if (process.env.LIFT_DUMP && tag.startsWith('t 4.0')) {
    const k = ang[0][0];
    for (let i = k - 3; i <= k + 3; i++) console.log(`  node ${i}: ${[0, 1, 2].map((d) => (1e3 * c.x[3 * i + d]).toFixed(1)).join(' ')} mm`);
  }
  console.log(`${tag}: length ${len.toFixed(3)} m, strain ${minS.toExponential(1)}..${maxS.toExponential(1)}, off the ground from node ${lifted[0]}, ` +
    `largest angles ${ang.slice(0, 4).map(([i, a]) => `${i}:${a.toFixed(1)}`).join(' ')}`);
};
for (let f = 0; f < 240; f++) {
  const t = Math.min(1, f / 60);
  c.heldTarget = [x0 - 0.3 * t, mat.diameter / 2 + 1.5 * t, 0];
  c.step(1 / 60);
  if (f % 30 === 29) report(`t ${((f + 1) / 60).toFixed(1)} s`);
}
