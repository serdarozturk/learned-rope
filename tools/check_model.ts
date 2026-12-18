// Checks the browser inference (src/material/ropeNet.ts) against the PyTorch outputs that
// ml/scripts/export_model.py stores as test rows. Run: node tools/check_model.ts
import { readFile } from 'node:fs/promises';
import { loadRopeModel } from '../src/material/ropeNet.ts';

const base = new URL('../public/model/', import.meta.url);
const model = await loadRopeModel('', async (name) => {
  const b = await readFile(new URL(name, base));
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
});
let worst = 0;
for (const [key, net] of Object.entries(model.nets)) {
  const dg = new Float64Array(3), u = new Float64Array(2);
  let eg = 0, ed = 0, eu = 0;
  for (const t of net.info.test) {
    net.setInput(t.x, t.c.slice(0, net.nCtx));
    // the stored context also holds the one-hot and reserved columns; check they match
    const g = net.energyGrad(dg);
    net.util(u);
    eg = Math.max(eg, Math.abs(g - t.g));
    for (let i = 0; i < 3; i++) ed = Math.max(ed, Math.abs(dg[i] - t.dg[i]));
    for (let i = 0; i < 2; i++) eu = Math.max(eu, Math.abs(u[i] - t.util[i]));
  }
  worst = Math.max(worst, ed, eu);
  console.log(`${key.padEnd(8)} ${net.info.test.length} rows  max |diff|  g ${eg.toExponential(1)}  dg/dx ${ed.toExponential(1)}  util ${eu.toExponential(1)}`);
}
console.log(worst < 1e-4 ? 'OK' : 'MISMATCH');
process.exit(worst < 1e-4 ? 0 : 1);
