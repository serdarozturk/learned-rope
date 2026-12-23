// First-loading curves of the demo's ropes as JSON (tension in N at strains 0, 0.001, ... 0.45),
// for hand calculations outside the solver (tools/knot_drop.py).
//   node first_loading.mjs nylon nylon_learned > curves.json
import { readFile } from 'node:fs/promises';
import { loadLearnedMaterials } from '../demo/rope/learned';
import { MATERIALS } from '../demo/rope/materials';

const mats = [...MATERIALS, ...await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
})];
const out: Record<string, { mbl: number; mu: number; T: number[] }> = {};
for (const key of process.argv.slice(2)) {
  const m = mats.find((q) => q.key === key)!, law = m.segmentLaw?.();
  const T = Array.from({ length: 451 }, (_, i) => (law ? law.force(i / 1000, i / 1000, 0, 1) : m.tension(i / 1000)));
  out[key] = { mbl: m.mbl, mu: m.mu, T };
}
console.log(JSON.stringify(out));
