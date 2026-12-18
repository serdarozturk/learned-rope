// Capstan friction on a bar (Chain.contacts): a rope over a bar, half a turn, a weight on each
// leg. With weights m1 > m2 the rope holds while m1 / m2 < e^(mu pi) and slides above it with
// a = g (m1 - q m2) / (m1 + q m2), q = e^(mu pi) (light rope). Prints the leg tensions' ratio,
// the heavy weight's acceleration and the expected one.
//   node /tmp/capstan.mjs [material filter] [mu] [ratios] [bar radius m]
//   env: CAP_DRAG (air drag, default 0), CAP_NOBEND, CAP_ITER, CAP_SLIP, CAP_DEBUG (node states)
import { readFile } from 'node:fs/promises';
import { Chain, G } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';

const learned = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
const only = process.argv[2] ?? 'learned';
const MU = Number(process.argv[3] ?? 0.2);
const RATIOS = (process.argv[4] ?? '1.5,2.5').split(',').map(Number);
const BR = Number(process.argv[5] ?? 0.01);
const N = 161, dt = 1 / 60, M2 = 20, LEG = 2;
const q = Math.exp(MU * Math.PI);

for (const mat of learned.filter((m) => m.key.includes(only) && !m.key.includes('shockcord'))) {
  for (const ratio of RATIOS) {
    const bar = { x: 0, y: 6, r: BR, z0: -0.6, z1: 0.6, mu: MU };
    const R = bar.r + mat.diameter / 2 + 0.001, P: number[][] = [[-R, bar.y - LEG], [-R, bar.y]];
    for (let a = 1; a <= 24; a++) { const th = Math.PI - Math.PI * a / 24; P.push([R * Math.cos(th), bar.y + R * Math.sin(th)]); }
    P.push([R, bar.y - LEG]);
    const seg: number[] = [0];
    for (let j = 1; j < P.length; j++) seg.push(seg[j - 1] + Math.hypot(P[j][0] - P[j - 1][0], P[j][1] - P[j - 1][1]));
    const len = seg[seg.length - 1];
    const at = (t: number) => {
      let j = 1;
      while (j < P.length - 1 && seg[j] < t) j++;
      const u = (t - seg[j - 1]) / (seg[j] - seg[j - 1]);
      return [P[j - 1][0] + (P[j][0] - P[j - 1][0]) * u, P[j - 1][1] + (P[j][1] - P[j - 1][1]) * u, 0];
    };
    const c = new Chain(mat, Array.from({ length: N }, (_, i) => at(i * len / (N - 1))), 1);
    c.addBar(bar);
    if (process.env.CAP_SLIP) c.capstanSlip = Number(process.env.CAP_SLIP);
    // the chain's air drag acts on the weights too (0.3/s: -0.45 m/s^2 at 1.5 m/s)
    c.drag = Number(process.env.CAP_DRAG ?? 0);
    if (process.env.CAP_NOBEND) c.bendOn = false;
    if (process.env.CAP_ITER) c.iterations = Number(process.env.CAP_ITER);
    c.hang(0, M2); c.hang(N - 1, M2 * ratio);
    // the heavy weight's height every 0.25 s for 2 s, the light leg's (light side seg 0) and
    // heavy leg's tension ratio
    const y: number[] = [], tr: number[] = [], wa: number[] = [], yl: number[] = [];
    // the turn the friction sees: node angles on the bar plus the wrapped segments' arcs (deg)
    const caught = () => {
      let a = 0;
      for (let i = 1; i < N - 1; i++) {
        const o = 3 * i;
        if (Math.hypot(c.x[o] - bar.x, c.x[o + 1] - bar.y) > bar.r + mat.diameter / 2 * 1.4) continue;
        const ax = c.x[o] - c.x[o - 3], ay = c.x[o + 1] - c.x[o - 2], bx = c.x[o + 3] - c.x[o], by = c.x[o + 4] - c.x[o + 1];
        if (c.wrapSide[i - 1] === 0 && c.wrapSide[i] === 0) a += Math.abs(Math.atan2(ax * by - ay * bx, ax * bx + ay * by));
      }
      for (let k = 0; k < N - 1; k++) a += c.wrapAng[k];
      return a * 180 / Math.PI;
    };
    // equal weights for 2 s (the legs settle), the heavy one raised over 1 s, then 2 s measured
    c.hang(N - 1, M2);
    for (let s = 0; s < 180; s++) {
      c.hang(N - 1, M2 * (1 + (ratio - 1) * Math.max(0, Math.min(1, (s - 120) / 60))));
      c.step(dt);
    }
    for (let s = 0; s <= 120; s++) {
      if (process.env.CAP_DEBUG && s % 30 === 0) {   // friction state of the nodes on the bar
        let list = '';
        for (let i = 0; i < N; i++) if (c.cState[i] !== 0) {
          const o = 3 * i;
          list += ` ${i}:${'-.+S'[c.cState[i] + 1]}/v${(1000 * (c.v[o] * (c.x[o + 3] - c.x[o - 3]) + c.v[o + 1] * (c.x[o + 4] - c.x[o - 2])) / Math.hypot(c.x[o + 3] - c.x[o - 3], c.x[o + 4] - c.x[o - 2])).toFixed(0)}`;
        }
        let wr = '';
        for (let k = 0; k < N - 1; k++) {
          if (c.wrapSide[k] !== 0 || (k > 0 && c.wrapSide[k - 1] !== 0) || (k + 1 < N - 1 && c.wrapSide[k + 1] !== 0)) {
            wr += ` ${c.wrapSide[k] !== 0 ? 'w' : 's'}${k}:${(c.wrapAng[k] * 180 / Math.PI).toFixed(0)}deg T ${c.tension[k].toFixed(0)}`;
          }
        }
        let total = 0, total0 = 0;
        for (let k = 0; k < N - 1; k++) { total += c.segLen[k]; total0 += c.L0[k]; }
        wr += `; rope path ${total.toFixed(4)} m, rest ${total0.toFixed(4)} m`;
        console.log(`   t ${(s * dt).toFixed(2)}: node state (S stuck, + / - sliding) / v along rope (mm/s);${list};${wr}`);
      }
      if (s % 15 === 0) { y.push(c.x[3 * (N - 1) + 1]); yl.push(c.x[1]); tr.push(c.tension[N - 2] / Math.max(c.tension[0], 1e-9)); wa.push(caught()); }
      c.step(dt);
      if (c.brokeAt >= 0) break;
    }
    // acceleration over the 2 s measured, from rest or a slow creep
    const acc = -(y[8] - 2 * y[4] + y[0]) / 1;
    const m1 = M2 * ratio;
    const expect = ratio < q ? 0 : G * (m1 - q * M2) / (m1 + q * M2);
    console.log(`${mat.key} mu ${MU} (e^(mu pi) ${q.toFixed(2)}), m1/m2 ${ratio}: acceleration ${acc.toFixed(3)} m/s^2 ` +
      `(expected ${expect.toFixed(3)})${c.brokeAt >= 0 ? ' BROKE' : ''}\n   heavy weight drop (mm): ${y.map((v) => (1000 * (y[0] - v)).toFixed(0)).join(' ')}` +
      `\n   light weight drop (mm): ${yl.map((v) => (1000 * (yl[0] - v)).toFixed(0)).join(' ')}` +
      `\n   tension ratio: ${tr.map((v) => v.toFixed(2)).join(' ')}` +
      `\n   turn on the bar (deg, straight-segment nodes + arcs): ${wa.map((v) => v.toFixed(0)).join(' ')}`);
  }
}
