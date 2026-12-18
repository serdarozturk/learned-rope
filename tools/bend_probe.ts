// Bending moment of a learned rope against curvature, free bend (no pin), first loading: the
// energy network's M = m_scale dg/dx1 mbl d, at a few axial strains. Prints M and the secant
// bending stiffness EI = M / kappa, for a bending term in the chain (open item 6).
//   node /tmp/bend.mjs [rope filter]
import { readFile } from 'node:fs/promises';
import { RopeNet, type ModelIndex } from '../src/material/ropeNet';
import { loadLearnedMaterials } from '../demo/rope/learned';

const rd = async (n: string) => readFile(`${process.cwd()}/public/model/${n}`);
const index = JSON.parse((await rd('index.json')).toString()) as ModelIndex;
const wb = await rd('weights.bin');
const weights = new Float32Array(wb.buffer.slice(wb.byteOffset, wb.byteOffset + wb.byteLength));
const col = (n: string) => index.context.findIndex((c) => c.name === n);

// the chain's table (demo/rope/learned.ts bendTable)
const mats = await loadLearnedMaterials(async (n) => { const b = await rd(n); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer; });
for (const m of mats) {
  const t = m.bendM!;
  const row = t.M.map((M, i) => { const kd = t.kdMax * (i / (t.M.length - 1)) ** 2; return `${kd.toFixed(3)}: ${M.toExponential(2)}${i ? ` (EI ${(M / (kd / m.diameter)).toExponential(2)})` : ''}`; });
  console.log(`${m.key} table kd: M N m: ${row.join(' | ')}`);
}
for (const key of Object.keys(index.ropes).filter((k) => k.includes(process.argv[2] ?? ''))) {
  const net = new RopeNet(key, index, weights);
  const { mbl, d, ref, k_ref, m_scale, eps_train_max } = net.info;
  const x = new Float64Array(3), ctx = new Float64Array(net.nCtx), dg = new Float64Array(3);
  const at = (e: number, kd: number) => {
    x.fill(0); ctx.fill(0);
    x[0] = e / ref; x[1] = kd / k_ref;
    ctx[col('eps_lay')] = e / ref; ctx[col('kd_lay')] = kd / k_ref;
    ctx[col('eps_max')] = e / ref; ctx[col('dir')] = 1; ctx[col('kd_max')] = kd / k_ref;
    ctx[col('set')] = net.setFromMax(e) / ref;
    net.setInput(x, ctx);
    net.energyGrad(dg);
    return { N: dg[0] * mbl, M: m_scale * dg[1] * mbl * d };
  };
  console.log(`${key}: d ${d * 1e3} mm, k_ref ${k_ref.toPrecision(3)}, trained strain ${eps_train_max.toPrecision(3)}`);
  const kds = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5];
  for (const ef of [0, 0.05, 0.2, 0.5]) {
    const e = ef * eps_train_max;
    const row = kds.map((kd) => {
      const { M } = at(e, kd), kappa = kd / d;
      return `kd ${kd}: M ${M.toExponential(2)} EI ${(M / kappa).toExponential(2)}`;
    });
    console.log(`  strain ${e.toExponential(2)} (N ${(at(e, 0).N / 1e3).toFixed(2)} kN): ${row.join(' | ')}`);
  }
}
