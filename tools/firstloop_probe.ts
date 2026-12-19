// First-cycle energy loss of a learned rope law (headless): first loading 0 -> em, then unloading
// to zero strain; prints the loading and unloading work per metre, the loss fraction (what a
// drop's first catch keeps of it) and the strain where the force reaches zero (set).
//
//   node /tmp/firstloop.mjs [material] [em %]...      e.g. polyester_learned 3 6 9 11.6
import { readFile } from 'node:fs/promises';
import { loadLearnedMaterials } from '../demo/rope/learned';

const learned = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
const [key = 'polyester_learned', ...ems] = process.argv.slice(2);
for (const emS of ems.length ? ems : ['3', '6', '9']) {
  const mat = learned.find((m) => m.key === key)!;
  const law = mat.segmentLaw!();
  const em = Number(emS) / 100, n = 400;
  let wl = 0, wu = 0, fp = 0;
  for (let i = 1; i <= n; i++) {
    const e = (em * i) / n, f = law.force(e, e, 0, 1);
    wl += 0.5 * (f + fp) * em / n; fp = f;
  }
  const peak = fp;
  let eZero = 0;
  for (let i = n - 1; i >= 0; i--) {
    const e = (em * i) / n, f = law.force(e, em, em, -1);
    wu += 0.5 * (f + fp) * em / n; fp = f;
    if (f <= 0 && !eZero) eZero = e;
  }
  console.log(`${key} em ${emS} %: peak ${(peak / 1e3).toFixed(2)} kN, load ${wl.toFixed(1)} J/m, `
    + `unload ${wu.toFixed(1)} J/m, loss ${(100 * (1 - wu / wl)).toFixed(0)} %, zero force at ${(100 * eZero).toFixed(2)} %`);
}
