// First-loading curve of a learned rope near zero strain: the network evaluated directly
// (RopeMaterial.tension) against the chain's segment law (the tabulated first-loading curve).
//   node /tmp/law.mjs [material filter]
import { readFile } from 'node:fs/promises';
import { loadLearnedMaterials } from '../demo/rope/learned';

const learned = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
for (const mat of learned.filter((m) => m.key.includes(process.argv[2] ?? ''))) {
  const law = mat.segmentLaw!();
  console.log(`${mat.key}: trained to strain ${mat.trainedStrain}`);
  for (const e of [5e-5, 1e-4, 2e-4, 3e-4, 5e-4, 1e-3, 1.5e-3, 2e-3, 3e-3, 5e-3, 1e-2]) {
    const direct = mat.tension(e), tab = law.force(e, e, 0, 1);
    console.log(`  strain ${e.toExponential(1)}: network ${(direct / 1e3).toFixed(3)} kN, table ${(tab / 1e3).toFixed(3)} kN`);
  }
}
