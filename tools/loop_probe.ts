// Hysteresis loop probe of a learned rope law (headless). Runs one segment law (the chain's
// tables) through first loading to em, unloading to em - amp and reloading past em, and prints
// the work of the loop: the work put in on reloading must exceed the work given back on
// unloading (a loop that dissipates). 'raw' runs the network's branches without anchoring.
//
//   node /tmp/loop.mjs [material] [em %] [amplitude %] [cycles] [raw]
import { readFile } from 'node:fs/promises';
import { loadLearnedMaterials } from '../demo/rope/learned';

const [key = 'steel_learned', emS = '0.35', ampS = '0.1', cycS = '3'] = process.argv.slice(2);
const learned = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
const mat = learned.find((m) => m.key === key)!;
const law = mat.segmentLaw!();
const em = Number(emS) / 100, e1 = em - Number(ampS) / 100, n = 200;
let eMax = 0, er = 0, dir = 1;
const raw = process.argv[6] === 'raw';   // the network directly, without the chain's anchoring
const at = (e: number) => { eMax = Math.max(eMax, e); return raw ? mat.branch!(e, eMax, er, dir) : law.force(e, eMax, er, dir); };
for (let i = 1; i <= n; i++) at((em * i) / n);
console.log(`${mat.label}: first loading to ${(100 * em).toFixed(3)} % -> ${(at(em) / 1e3).toFixed(3)} kN`);
for (let c = 0; c < Number(cycS); c++) {
  let wUn = 0, wRe = 0, fp = at(em);
  dir = -1; er = em;
  const show: string[] = [];
  for (let i = 1; i <= n; i++) {
    const e = em - (em - e1) * i / n, f = at(e);
    wUn += 0.5 * (f + fp) * (em - e1) / n; fp = f;
    if (i % 50 === 0) show.push(`${(100 * e).toFixed(3)}% ${(f / 1e3).toFixed(3)}`);
  }
  dir = 1; er = e1;
  for (let i = 1; i <= n; i++) {
    const e = e1 + (em - e1) * i / n, f = at(e);
    wRe += 0.5 * (f + fp) * (em - e1) / n; fp = f;
    if (i % 50 === 0) show.push(`${(100 * e).toFixed(3)}% ${(f / 1e3).toFixed(3)}`);
  }
  console.log(`cycle ${c + 1}: ${show.join(' | ')}`);
  console.log(`  reload ${wRe.toFixed(3)} J/m, unload ${wUn.toFixed(3)} J/m, loop ${(wRe - wUn).toFixed(3)} J/m ` +
    `(${(100 * (wRe - wUn) / wRe).toFixed(1)} % of the reload work, ${wRe >= wUn ? 'dissipates' : 'CREATES ENERGY'})`);
}
