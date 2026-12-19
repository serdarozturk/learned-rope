// Settling test (headless): a block hung on the end of a 2 m rope, ramped in over 1 s, then left
// alone. A stable chain settles (losing energy through the rope's hysteresis and damping); the
// oscillation amplitude of the top tension is printed per 0.5 s.
//
//   node /tmp/osc.mjs [material] [kg] [variant: learned | elastic | nodamp]
import { readFile } from 'node:fs/promises';
import { Chain } from '../demo/rope/chain';
import { MATERIALS, RopeMaterial } from '../demo/rope/materials';
import { loadLearnedMaterials } from '../demo/rope/learned';

const [key = 'steel_learned', kgS = '1000', variant = 'learned', secS = '6'] = process.argv.slice(2);
const learned = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
let mat: RopeMaterial = [...MATERIALS, ...learned].find((m) => m.key === key)!;
if (variant === 'notime') mat = { ...mat, time: undefined };   // no rate factor and creep
// 'elastic': the learned first-loading curve both ways (no unloading branch)
if (variant === 'elastic' && mat.branch) {
  const br = mat.branch;
  mat = { ...mat, branch: (e, _em, er) => br(e, e, er, 1) };
}
const N = 81, KG = Number(kgS), dt = 1 / 60;
const chain = new Chain(mat, Array.from({ length: N }, (_, i) => [0, 3.2 - (2 * i) / (N - 1), 0]), 3);
chain.pin(0);
if (variant === 'nodamp') chain.tau = 0;
if (variant === 'elastic' || variant === 'nocache') chain.useLawCache = false;
if (variant === 'sub96') chain.substeps = 96;
if (variant === 'it8') chain.iterations = 8;
if (variant === 'noscale') chain.massScale = 0;
let lo = Infinity, hi = 0;
for (let s = 0; s < Number(secS) / dt; s++) {
  chain.hang(N - 1, KG * Math.min(1, s / 60));
  chain.step(dt);
  const T = chain.tension[0];
  lo = Math.min(lo, T); hi = Math.max(hi, T);
  if ((s + 1) % 30 === 0) {
    const rf = (chain as unknown as { rateFactor: Float64Array }).rateFactor;
    let rlo = Infinity, rhi = 0;
    for (let k = 0; k < N - 1; k++) { rlo = Math.min(rlo, rf[k]); rhi = Math.max(rhi, rf[k]); }
    console.log(`${((s + 1) * dt).toFixed(1)} s  T ${(lo / 1e3).toFixed(2)} .. ${(hi / 1e3).toFixed(2)} kN` +
      `  epsMax ${(100 * chain.epsMax[0]).toFixed(3)} %  epsSet ${(100 * chain.epsSet[0]).toFixed(3)} %  dir ${chain.dir[0]}` +
      (mat.time ? `  rate factor ${rlo.toFixed(3)}..${rhi.toFixed(3)}` : ''));
    lo = Infinity; hi = 0;
  }
}
