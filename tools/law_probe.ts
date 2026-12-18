// First-loading curve of a learned rope near zero strain: the network evaluated directly
// (RopeMaterial.tension) against the chain's segment law (the tabulated first-loading curve).
//   node /tmp/law.mjs [material filter] [strain list, comma separated]
import { readFile } from 'node:fs/promises';
import { loadLearnedMaterials } from '../demo/rope/learned';

const learned = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
for (const mat of learned.filter((m) => m.key.includes(process.argv[2] ?? ''))) {
  const law = mat.segmentLaw!();
  console.log(`${mat.key}: trained to strain ${mat.trainedStrain}`);
  const list = process.argv[3] ? process.argv[3].split(',').map(Number) : [5e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 1.5e-3, 2e-3, 3e-3, 5e-3, 1e-2];
  for (const e of list) {
    const direct = mat.tension(e), tab = law.force(e, e, 0, 1);
    // set strain after a maximum e, and the unloading branch from e at 3/4 and 1/2 of e
    const un = [0.75, 0.5].map((f) => (mat.branch!(f * e, e, e, -1) / 1e3).toFixed(3)).join(' / ');
    // loading again after a reversal at half the strain: (nearly) the first-loading force
    const re = (mat.branch!(e, e, 0.5 * e, 1) / 1e3).toFixed(3);
    console.log(`  strain ${e.toExponential(1)}: network ${(direct / 1e3).toFixed(3)} kN, table ${(tab / 1e3).toFixed(3)} kN; ` +
      `after a reversal at half of it ${re} kN; set ${mat.setStrain!(e).toExponential(2)}; unloading at 0.75 / 0.5 of it ${un} kN`);
  }
}
