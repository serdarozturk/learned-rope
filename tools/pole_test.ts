// Capstan friction on a vertical pole (Chain bars with `vertical`): a rope wound round a pole
// (phi = pi + 2 pi turns, no pitch: the chain has no rope-rope contact), both legs horizontal
// to a frictionless pulley (a bar along z) and down to a weight. With m1 > m2 the rope holds
// while m1 / m2 < e^(mu phi) and slides above it with a = g (m1 - q m2) / (m1 + q m2),
// q = e^(mu phi). The same check as capstan_test.ts, round the other axis.
//   node /tmp/pole.mjs [material filter] [mu] [ratios] [extra turns]
import { readFile } from 'node:fs/promises';
import { type Bar, Chain, G } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';

const learned = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
const only = process.argv[2] ?? 'learned';
const MU = Number(process.argv[3] ?? 0.2);
const RATIOS = (process.argv[4] ?? '1.5,2.5').split(',').map(Number);
const TURNS = Number(process.argv[5] ?? 0);
const N = 201, dt = 1 / 60, M2 = 20, LEG = 2, LB = 0.8, Y0 = 6, PR = 0.05, RB = 0.03;
const PHI = Math.PI * (1 + 2 * TURNS), q = Math.exp(MU * PHI);

for (const mat of learned.filter((m) => m.key.includes(only) && !m.key.includes('shockcord'))) {
  for (const ratio of RATIOS) {
    const rr = mat.diameter / 2, Rp = PR + rr + 0.001, Rb = RB + rr + 0.001;
    const pole: Bar = { x: 0, y: 0, r: PR, z0: 0, z1: 10, mu: MU, vertical: true };
    const pulley: Bar = { x: -LB, y: Y0 - Rb, r: RB, z0: -0.5, z1: 0.5, mu: 0 };
    // leg A: up the pulley's far side, over it, along +x at z = Rp to the pole; round the pole
    // (theta from pi/2 down by phi); leg B along -x at z = -Rp, over the pulley, down
    const P: number[][] = [[-LB - Rb, Y0 - Rb - LEG, Rp], [-LB - Rb, Y0 - Rb, Rp]];
    for (let a = 1; a <= 8; a++) { const th = Math.PI - Math.PI / 2 * a / 8; P.push([-LB + Rb * Math.cos(th), Y0 - Rb + Rb * Math.sin(th), Rp]); }
    const nc = Math.ceil(24 * PHI / Math.PI);
    for (let a = 0; a <= nc; a++) { const th = Math.PI / 2 - PHI * a / nc; P.push([Rp * Math.cos(th), Y0, Rp * Math.sin(th)]); }
    for (let a = 0; a <= 8; a++) { const th = Math.PI / 2 + Math.PI / 2 * a / 8; P.push([-LB + Rb * Math.cos(th), Y0 - Rb + Rb * Math.sin(th), -Rp]); }
    P.push([-LB - Rb, Y0 - Rb - LEG, -Rp]);
    const seg: number[] = [0];
    for (let j = 1; j < P.length; j++) seg.push(seg[j - 1] + Math.hypot(P[j][0] - P[j - 1][0], P[j][1] - P[j - 1][1], P[j][2] - P[j - 1][2]));
    const len = seg[seg.length - 1];
    const at = (t: number) => {
      let j = 1;
      while (j < P.length - 1 && seg[j] < t) j++;
      const u = (t - seg[j - 1]) / (seg[j] - seg[j - 1]);
      return [0, 1, 2].map((d) => P[j - 1][d] + (P[j][d] - P[j - 1][d]) * u);
    };
    const c = new Chain(mat, Array.from({ length: N }, (_, i) => at(i * len / (N - 1))), 1);
    c.addBar(pole); c.addBar(pulley);
    c.drag = 0;
    // the turn the friction sees on the pole: wrapped arcs, plus node corners near the pole (deg)
    const caught = () => {
      let a = 0;
      for (let k = 0; k < N - 1; k++) if (c.wrapSide[k] !== 0 && c.wrapBar[k] === 0) a += c.wrapAng[k];
      for (let i = 1; i < N - 1; i++) {
        const o = 3 * i;
        if (Math.hypot(c.x[o], c.x[o + 2]) > Rp + 0.4 * rr) continue;
        if (c.wrapSide[i - 1] !== 0 || c.wrapSide[i] !== 0) continue;
        const ax = c.x[o] - c.x[o - 3], az = c.x[o + 2] - c.x[o - 1], bx = c.x[o + 3] - c.x[o], bz = c.x[o + 5] - c.x[o + 2];
        a += Math.abs(Math.atan2(ax * bz - az * bx, ax * bx + az * bz));
      }
      return a * 180 / Math.PI;
    };
    const y: number[] = [], tr: number[] = [], wa: number[] = [], yl: number[] = [], cy: number[] = [];
    c.hang(0, M2); c.hang(N - 1, M2);
    for (let s = 0; s < 180; s++) {
      c.hang(N - 1, M2 * (1 + (ratio - 1) * Math.max(0, Math.min(1, (s - 120) / 60))));
      c.step(dt);
    }
    const mid = Math.round((N - 1) / 2);
    for (let s = 0; s <= 120; s++) {
      if (s % 15 === 0) {
        y.push(c.x[3 * (N - 1) + 1]); yl.push(c.x[1]); cy.push(c.x[3 * mid + 1]);
        tr.push(c.tension[N - 2] / Math.max(c.tension[0], 1e-9)); wa.push(caught());
      }
      c.step(dt);
      if (c.brokeAt >= 0) break;
      if (process.env.POLE_DEBUG && s % 60 === 0) {   // friction runs: nodes, sum mu phi, state
        const cc = c as any, runs: string[] = [];
        for (let i = 1; i < N - 1; i++) {
          if (cc.cMphi[i] === 0) continue;
          let j = i, mp = 0;
          for (; j < N - 1 && cc.cMphi[j] > 0; j++) mp += cc.cMphi[j];
          runs.push(`${i}-${j - 1}: mu phi ${mp.toFixed(3)} (q ${Math.exp(mp).toFixed(2)}) state ${cc.cState[i]} T ${(c.tension[i - 1] / 1e3).toFixed(3)}/${(c.tension[j - 1] / 1e3).toFixed(3)}`);
          i = j;
        }
        console.log(`   t ${(s * dt).toFixed(1)} runs: ${runs.join('; ')}`);
      }
    }
    const acc = -(y[8] - 2 * y[4] + y[0]) / 1;
    const m1 = M2 * ratio;
    const expect = ratio < q ? 0 : G * (m1 - q * M2) / (m1 + q * M2);
    console.log(`${mat.key} pole mu ${MU}, ${(PHI * 180 / Math.PI).toFixed(0)} deg (e^(mu phi) ${q.toFixed(2)}), m1/m2 ${ratio}: ` +
      `acceleration ${acc.toFixed(3)} m/s^2 (expected ${expect.toFixed(3)})${c.brokeAt >= 0 ? ' BROKE' : ''}` +
      `\n   heavy weight drop (mm): ${y.map((v) => (1000 * (y[0] - v)).toFixed(0)).join(' ')}` +
      `\n   light weight drop (mm): ${yl.map((v) => (1000 * (yl[0] - v)).toFixed(0)).join(' ')}` +
      `\n   tension ratio: ${tr.map((v) => v.toFixed(2)).join(' ')}` +
      `\n   turn on the pole (deg): ${wa.map((v) => v.toFixed(0)).join(' ')}` +
      `\n   coil height change (mm): ${cy.map((v) => (1000 * (v - Y0)).toFixed(0)).join(' ')}`);
  }
}
