// The demo's cut scene on the CPU chain: a 2 m rope hanging from a beam, one segment in the middle
// cut (Chain.cutSegment), the weight raised from zero to 1.3 x MBL in 14 s as in the demo. Break
// load (weight at the break) and where it broke, over several strength draws, against the
// expected cutEff x MBL and the fibre-level cut tests.
//   node /tmp/e_cut_scene.mjs [seeds]      env CS_ROPES (default the three learned ropes with cut data)
import { readFile } from 'node:fs/promises';
import { Chain, G } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';
import { CUTS, MATERIALS } from '../demo/rope/materials';

const mats = [...MATERIALS, ...await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
})];
const seeds = Number(process.argv[2] ?? 6);
const ROPES = (process.env.CS_ROPES ?? 'nylon_learned,polyester_learned,steel_learned').split(',');
const N = 81, L = 2, dt = 1 / 60, RAMP = 14, SEG = (N - 1) / 2;

function run(key: string, c: number, seed: number) {
  const mat = mats.find((m) => m.key === key)!;
  const ch = new Chain(mat, Array.from({ length: N }, (_, i) => [0, 3.2 - (i * L) / (N - 1), 0]), seed);
  ch.pin(0);
  if (c > 0) ch.cutSegment(SEG, c);
  const top = 1.3 * mat.mbl / G;
  let kg = 0;
  for (let t = 0; t < RAMP + 2 && ch.brokeAt < 0; t += dt) {
    kg = Math.min(top, kg + (top / RAMP) * dt);
    ch.hang(N - 1, kg);
    ch.step(dt);
  }
  return { load: ch.brokeAt >= 0 ? kg * G : NaN, atCut: ch.brokeAt === SEG, mbl: mat.mbl };
}

for (const key of ROPES) {
  const base = key.replace(/_learned$/, '');
  const mat = mats.find((m) => m.key === key)!;
  const intact = Array.from({ length: seeds }, (_, s) => run(key, 0, 100 + s).load / mat.mbl);
  const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length;
  console.log(`== ${key}: intact ${mean(intact).toFixed(3)} MBL (${Math.min(...intact).toFixed(2)}-${Math.max(...intact).toFixed(2)})`);
  for (const cut of CUTS[base] ?? []) {
    const r = Array.from({ length: seeds }, (_, s) => run(key, cut.c, 100 + s));
    const loads = r.map((x) => x.load / mat.mbl);
    console.log(`${cut.label.padEnd(28)} expected ${mat.cutEff!(cut.c).toFixed(3)}, fibre test ${cut.ref.toFixed(3)}; ` +
      `broke at ${mean(loads).toFixed(3)} MBL (${Math.min(...loads).toFixed(2)}-${Math.max(...loads).toFixed(2)}), ` +
      `at the cut ${r.filter((x) => x.atCut).length}/${seeds}`);
  }
}
