// Strength on a pin from the learned utilisation network (headless): first loading of a
// uniform segment, straight and wrapped 180 deg round a pin of diameter D, with the inputs the
// chain would give (curvature x d = 2 / (D/d + 1), lay average, pin curvature d / D, contact line
// load = tension x curvature). The rope breaks where the largest fiber utilisation reaches its
// value at the straight break (tension = mbl); the tension there / mbl is the bend efficiency.
//
//   node /tmp/util.mjs
import { readFile } from 'node:fs/promises';
import { RopeNet, type ModelIndex } from '../src/material/ropeNet';

const root = `${process.cwd()}/public/model/`;
const index = JSON.parse(await readFile(root + 'index.json', 'utf8')) as ModelIndex;
const wb = await readFile(root + 'weights.bin');
const weights = new Float32Array(wb.buffer.slice(wb.byteOffset, wb.byteOffset + wb.byteLength));
const QN = Number(process.argv[2] ?? 1.6);
const LAY: Record<string, number> = { rope3: 4.4, braid: 3.75, steel: 14, elastic: 1 };   // lay / d
// reference sim, 5 seeds (notes "Bend sweep with 5 seeds"), D/d 1 / 2 / 4 / 8
const REF: Record<string, number[]> = { rope3: [0.41, 0.62, 0.77, 0.91], braid: [0.64, 0.60, 0.74, 0.90], steel: [0.66, 0.64, 0.59, 0.75] };

for (const key of index.families) {
  const net = new RopeNet(key, index, weights);
  const { ref, k_ref, eps_train_max: eTop } = net.info;
  const x = new Float64Array(3), c = new Float64Array(net.nCtx), dg = new Float64Array(3), u = new Float64Array(2);
  // N / mbl and util_max at strain e, curvature kd (0: straight), pin D/d
  const at = (e: number, Dd: number) => {
    const kd = Dd > 0 ? 2 / (Dd + 1) : 0;
    const wrapOverLay = Dd > 0 ? Math.PI * (Dd + 1) / 2 / LAY[key] : 0;
    const kdl = kd * Math.min(1, wrapOverLay);
    let N = 0;
    for (let it = 0; it < 4; it++) {
      x[0] = e / ref; x[1] = kd / k_ref; x[2] = 0;
      c.fill(0);
      c[0] = e / ref; c[1] = kdl / k_ref; c[3] = e / ref; c[4] = 0; c[5] = 1; c[6] = kd / k_ref;
      c[7] = Dd > 0 ? 1 / Dd : 0; c[8] = 10 * QN * N * kd; c[14] = net.setFromMax(e) / ref;
      net.setInput(x, c);
      net.energyGrad(dg);
      N = dg[0];
    }
    net.util(u);
    return [N, u[0], u[1]];
  };
  // straight: util at N = 1
  let U0 = NaN, eBreak = NaN;
  const n = 400;
  let prev = at(0, 0);
  for (let i = 1; i <= n; i++) {
    const e = eTop * 1.1 * i / n, cur = at(e, 0);
    if (prev[0] < 1 && cur[0] >= 1) {
      const f = (1 - prev[0]) / (cur[0] - prev[0]);
      U0 = prev[1] + f * (cur[1] - prev[1]); eBreak = e;
    }
    prev = cur;
  }
  const line: string[] = [];
  for (const Dd of [1, 2, 4, 8]) {
    let eff = NaN, p = at(0, Dd);
    for (let i = 1; i <= n; i++) {
      const e = eTop * 1.1 * i / n, cur = at(e, Dd);
      if (p[1] < U0 && cur[1] >= U0) { eff = p[0] + (cur[0] - p[0]) * (U0 - p[1]) / (cur[1] - p[1]); break; }
      p = cur;
    }
    line.push(`D/d ${Dd}: ${eff.toFixed(2)}` + (REF[key] ? ` (ref ${REF[key][[1, 2, 4, 8].indexOf(Dd)]})` : ''));
  }
  console.log(`${key}: straight break N = 1 at strain ${(100 * eBreak).toFixed(2)} %, util_max there ${U0.toFixed(3)}; ${line.join(', ')}`);
  // util along the straight first loading
  const rows: string[] = [];
  for (const fr of [0.2, 0.4, 0.6, 0.8, 1.0]) {
    const e = eBreak * fr, r = at(e, 0);
    rows.push(`${(100 * e).toFixed(2)}%: N ${r[0].toFixed(3)} util ${r[1].toFixed(3)}/${r[2].toFixed(3)}`);
  }
  console.log('   straight: ' + rows.join(' | '));
  // util at the reference sim's break load on each pin (qn: contact line load ~1.6 N kd, as the
  // peak over the pin slabs in the data)
  if (REF[key]) {
    const pr: string[] = [];
    [1, 2, 4, 8].forEach((Dd, j) => {
      let p = at(0, Dd);
      for (let i = 1; i <= n; i++) {
        const e = eTop * 1.1 * i / n, cur = at(e, Dd);
        if (p[0] < REF[key][j] && cur[0] >= REF[key][j]) { pr.push(`D/d ${Dd} at N ${REF[key][j]}: util ${cur[1].toFixed(2)}/${cur[2].toFixed(2)}`); break; }
        p = cur;
      }
    });
    console.log('   at the reference break: ' + pr.join(' | '));
    // break rule of the chain: tension >= mbl, or util_max >= Uf, Uf = U0 + (Up - U0) min(1, kd / KDW)
    let KDW = 0.2;
    const effOf = (Up: number, Dd: number) => {
      const kd = 2 / (Dd + 1), Uf = U0 + (Up - U0) * Math.min(1, kd / KDW);
      let p = at(0, Dd);
      for (let i = 1; i <= n; i++) {
        const e = eTop * 1.1 * i / n, cur = at(e, Dd);
        if (cur[0] >= 1) return 1;
        if (p[1] < Uf && cur[1] >= Uf) return p[0] + (cur[0] - p[0]) * (Uf - p[1]) / (cur[1] - p[1]);
        p = cur;
      }
      return NaN;
    };
    // fit within the data's pin sizes (steel: D/d >= 2.2)
    const use = [1, 2, 4, 8].map((Dd) => key !== 'steel' || Dd >= 2);
    let best = [Infinity, 0, 0.2];
    for (const kw of [0.1, 0.2, 0.35, 0.5, 0.75, 1.0]) {
      KDW = kw;
      for (let Up = 0.8; Up <= 1.3001; Up += 0.02) {
        let s = 0;
        [1, 2, 4, 8].forEach((Dd, j) => { if (use[j]) s += (effOf(Up, Dd) - REF[key][j]) ** 2; });
        if (s < best[0]) best = [s, Up, kw];
      }
    }
    const Up = best[1];
    KDW = best[2];
    const nUse = use.filter(Boolean).length;
    console.log(`   threshold on bends ${Up.toFixed(2)}, full at kd ${KDW}: efficiency ` + [1, 2, 4, 8].map((Dd, j) => `D/d ${Dd} ${effOf(Up, Dd).toFixed(2)} (ref ${REF[key][j]})`).join(', ') +
      `; rms ${Math.sqrt(best[0] / nUse).toFixed(3)}`);
  }
}
