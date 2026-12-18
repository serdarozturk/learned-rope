// How much the learned axial law changes on a bar (open item 6): first loading of a uniform
// segment, N / mbl at the same strain straight and wrapped round a pin of diameter D, with the
// inputs util_probe.ts gives (curvature x d = 2 / (D/d + 1), lay average, pin curvature d / D,
// contact line load = QN x tension x curvature). The chain feeds the straight inputs on a bar;
// a ratio near 1 means the bar inputs would not change its forces.
//
//   node /tmp/contact.mjs [QN]
import { readFile } from 'node:fs/promises';
import { RopeNet, type ModelIndex } from '../src/material/ropeNet';

const root = `${process.cwd()}/public/model/`;
const index = JSON.parse(await readFile(root + 'index.json', 'utf8')) as ModelIndex;
const wb = await readFile(root + 'weights.bin');
const weights = new Float32Array(wb.buffer.slice(wb.byteOffset, wb.byteOffset + wb.byteLength));
const QN = Number(process.argv[2] ?? 1.6);
const LAY: Record<string, number> = { rope3: 4.4, braid: 3.75, steel: 14, elastic: 1 };   // lay / d
const col = (n: string) => index.context.findIndex((c) => c.name === n);

for (const key of index.families) {
  const net = new RopeNet(key, index, weights);
  const { ref, k_ref, eps_train_max: eTop } = net.info;
  const x = new Float64Array(3), c = new Float64Array(net.nCtx), dg = new Float64Array(3);
  // N / mbl at strain e on a pin D/d (0: straight); contact inputs off with bare
  const at = (e: number, Dd: number, bare = false) => {
    const kd = Dd > 0 ? 2 / (Dd + 1) : 0;
    const kdl = kd * Math.min(1, Dd > 0 ? Math.PI * (Dd + 1) / 2 / LAY[key] : 0);
    let N = 0;
    for (let it = 0; it < 4; it++) {
      x.fill(0); c.fill(0);
      x[0] = e / ref; x[1] = kd / k_ref;
      c[col('eps_lay')] = e / ref; c[col('kd_lay')] = kdl / k_ref; c[col('eps_max')] = e / ref;
      c[col('dir')] = 1; c[col('kd_max')] = kd / k_ref; c[col('set')] = net.setFromMax(e) / ref;
      if (!bare && Dd > 0) { c[col('pin_curv')] = 1 / Dd; c[col('qn')] = 10 * QN * N * kd; }
      net.setInput(x, c);
      net.energyGrad(dg);
      N = dg[0];
      if (bare) break;
    }
    return N;
  };
  // strain of the straight break
  let eB = eTop;
  for (let i = 1; i <= 400; i++) { const e = eTop * 1.1 * i / 400; if (at(e, 0) >= 1) { eB = e; break; } }
  console.log(`${key}: straight N = 1 at strain ${(100 * eB).toFixed(2)} %`);
  for (const Dd of [1, 2, 4, 8, 16]) {
    const row: string[] = [];
    for (const fr of [0.1, 0.3, 0.6, 0.9]) {
      const e = eB * fr, N0 = at(e, 0), Nb = at(e, Dd, true), Nc = at(e, Dd);
      row.push(`${(100 * fr).toFixed(0)}%: straight ${N0.toFixed(3)} bent ${Nb.toFixed(3)} (${(Nb / N0).toFixed(2)}) +contact ${Nc.toFixed(3)} (${(Nc / N0).toFixed(2)})`);
    }
    console.log(`  D/d ${Dd}: ${row.join(' | ')}`);
  }
}
