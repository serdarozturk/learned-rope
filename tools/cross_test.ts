// Contact between different ropes (demo/rope/ropeContacts.ts) on the CPU chain. Per case, with the
// contact on and off: the smallest distance between the two ropes in units of the gap they should keep,
// how often a part went through (counted per frame), the peak tensions, breaks, the fastest node at the
// end and the time per frame.
//   throw: a rope's free end swung across another one that carries a weight
//   drape: a loose rope dropped across a taut one between two posts
//   press: a hand (600 N) pulls a slack rope sideways against a loaded one and holds it there
//   free:  two loose ropes meet without gravity (drag off): the momentum has to stay
//   node bundle.mjs [material a] [material b] [cases]
import { readFile } from 'node:fs/promises';
import { Chain, closest } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';
import { ropeGap, stepTogether } from '../demo/rope/ropeContacts';

const mats = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
const pick = (k: string) => mats.find((m) => m.key.includes(k))!;
const ma = pick(process.argv[2] ?? 'nylon'), mb = pick(process.argv[3] ?? 'polyester');
const cases = (process.argv[4] ?? 'throw,drape,press,free').split(',');
const h = 1 / 60, N = 61;
const line = (a: number[], b: number[]) => Array.from({ length: N }, (_, i) => a.map((v, d) => v + (b[d] - v) * i / (N - 1)));
const near = [0, 0, 0, 0, 0], old = [0, 0, 0, 0, 0];

for (const name of cases) for (const on of [true, false]) {
  let A: Chain, B: Chain, T = 3, drive = (_t: number) => {}, g = true;
  if (name === 'throw') {
    A = new Chain(ma, line([0, 3, 0], [0, 1, 0]), 1); A.pin(0); A.hang(N - 1, 50);
    B = new Chain(mb, line([0.6, 3, 0.003], [2.2, 2.0, -0.003]), 2); B.pin(0);
  } else if (name === 'drape') {
    A = new Chain(ma, line([-1, 1.2, 0], [1, 1.2, 0]), 1); A.pin(0); A.pin(N - 1);
    B = new Chain(mb, line([0.03, 1.5, -1], [0, 1.5, 0.8]), 2);
  } else if (name === 'press') {
    A = new Chain(ma, line([0, 3, 0], [0, 1, 0]), 1); A.pin(0); A.hang(N - 1, 50);
    B = new Chain(mb, line([0.5, 2, -1], [0.5, 2, 1]), 2); B.pin(0);
    const b = B;
    drive = (t) => { if (t >= 0.2 && b.held < 0) b.grab(N - 1); if (b.held >= 0) b.heldTarget = [0.5 - 1.6 * Math.min(1, (t - 0.2) / 1), 2, 1]; };
  } else {
    A = new Chain(ma, line([-0.5, 2, 0], [0.5, 2, 0]), 1); B = new Chain(mb, line([0.1, 1.8, -0.5], [0.05, 1.8, 0.5]), 2);
    for (let i = 0; i < N; i++) B.v[3 * i + 1] = 3;
    A.drag = B.drag = 0; T = 0.5; g = false;
  }
  for (const c of [A, B]) c.selfGap = 2 * Math.max(c.mat.diameter, 0.006);
  const ropes = [A, B], gap = ropeGap(A, B);
  const mom = () => [0, 1, 2].map((d) => ropes.reduce((s, c) => { for (let i = 0; i < N; i++) s += c.mass[i] * c.v[3 * i + d]; return s; }, 0));
  if (!g) for (const c of ropes) { const f = c.predict.bind(c); c.predict = (hh, s, S) => { for (let i = 0; i < N; i++) c.v[3 * i + 1] += 9.81 * hh * c.mass[i] * c.w[i]; f(hh, s, S); }; }
  const kin = () => ropes.reduce((s, c) => { for (let i = 0; i < 3 * N; i++) s += 0.5 * c.mass[Math.floor(i / 3)] * c.v[i] ** 2; return s; }, 0);
  const m0 = mom(), e0 = kin(), q = new Float64Array(6 * N), was = new Float64Array(6 * N);
  let dMin = Infinity, through = 0, ms = 0, vEnd = 0, late = 0, lateN = 0;
  for (let s = 0; s * h < T; s++) {
    drive(s * h);
    was.set(A.x); was.set(B.x, 3 * N);
    const t0 = performance.now();
    if (on) stepTogether(ropes, h); else for (const c of ropes) c.step(h);
    ms += performance.now() - t0;
    q.set(A.x); q.set(B.x, 3 * N);
    let dn = Infinity;
    for (let i = 0; i < N - 1; i++) for (let j = 0; j < N - 1; j++) {
      closest(q, 3 * i, 3 * (N + j), near);
      const d = Math.hypot(near[2], near[3], near[4]); dn = Math.min(dn, d);
      if (d > 0.15) continue;
      closest(was, 3 * i, 3 * (N + j), old);
      const inner = (e: number[]) => e[0] > 0 && e[0] < 1 && e[1] > 0 && e[1] < 1;
      if (inner(near) && inner(old) && near[2] * old[2] + near[3] * old[3] + near[4] * old[4] < 0) through++;
    }
    dMin = Math.min(dMin, dn);
    if (s * h > T - 0.5) { late += dn; lateN++; for (const c of ropes) for (let i = 0; i < 3 * N; i++) vEnd = Math.max(vEnd, Math.abs(c.v[i])); }
  }
  const m1 = mom(), e1 = kin();
  console.log(`${name.padEnd(6)} ${ma.key.slice(0, 5)}/${mb.key.slice(0, 5)} contact ${on ? 'on ' : 'off'}: nearest ${(dMin / gap).toFixed(2)} gap, last 0.5 s ${(late / lateN / gap).toFixed(2)}, went through ${through}; ` +
    `peaks ${ropes.map((c) => (c.peak / 1e3).toFixed(2)).join(' / ')} kN${ropes.some((c) => c.brokeAt >= 0) ? ' BROKE' : ''}; fastest at the end ${vEnd.toFixed(2)} m/s; ${(ms / T * h).toFixed(1)} ms/frame` +
    (g ? '' : `; momentum ${m0.map((v) => v.toFixed(4)).join(' ')} -> ${m1.map((v) => v.toFixed(4)).join(' ')} N s, kinetic energy ${e0.toFixed(3)} -> ${e1.toFixed(3)} J`));
}
