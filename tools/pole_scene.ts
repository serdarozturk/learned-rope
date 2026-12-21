// The demo's pole scene on the CPU chain: a 3 m rope on the ground, tied to a stake; the hand
// (8 m/s at most) takes its free end, carries it round the pole at radius RH for TURNS turns at
// 0.5 m height, then pulls it away from the pole. Prints, every 0.25 s, the largest tension (and
// its segment), the peak, the turn on the pole and the tensions on its two sides, and the hand
// force.
//   node /tmp/pole_scene.mjs [material filter] [turns] [radius] [pull distance]
//   env: PS_TRACE=t0,t1 (every substep's largest tension between t0 and t1 s), PS_KG (a weight
//   on the free end, default none), PS_HAND (hand speed, m/s), PS_MU (pole friction)
import { readFile } from 'node:fs/promises';
import { type Bar, Chain } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';

const learned = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
const only = process.argv[2] ?? 'nylon';
const TURNS = Number(process.argv[3] ?? 1.75);
const RH = Number(process.argv[4] ?? 0.15);
const PULL = Number(process.argv[5] ?? 2.0);
const KG = Number(process.env.PS_KG ?? 0), HAND_SPEED = Number(process.env.PS_HAND ?? 8);
const N = 81, LEN = 3.0, h = 1 / 60, HY = 0.5, STAKE = [-1.0, 0.25];
const POLE: Bar = { x: 0, y: 0, r: 0.05, z0: 0, z1: 1.2, mu: Number(process.env.PS_MU ?? 0.25), vertical: true };

for (const mat of learned.filter((m) => m.key.includes(only))) {
  const rr = mat.diameter / 2;
  const c = new Chain(mat, Array.from({ length: N }, (_, i) => [STAKE[0] + i * LEN / (N - 1), rr + 0.002, STAKE[1]]), 1);
  c.addBar(POLE); c.pin(0);
  // the weight ramps in as in the demo (0.5 x max(5, kg) per s)
  let kg = 0;
  const steps: string[] = [];
  let mouse = [0, 0, 0];
  const trace = process.env.PS_TRACE?.split(',').map(Number);
  const turn = () => {
    let phi = 0;
    for (let i = 1; i < N - 1; i++) {
      const o = 3 * i;
      if (Math.hypot(c.x[o], c.x[o + 2]) > POLE.r + c.nodeR[i] + 0.3 * c.radius) continue;
      const ax = c.x[o] - c.x[o - 3], az = c.x[o + 2] - c.x[o - 1], bx = c.x[o + 3] - c.x[o], bz = c.x[o + 5] - c.x[o + 2];
      phi += Math.abs(Math.atan2(ax * bz - az * bx, ax * bx + az * bz));
    }
    for (let k = 0; k < N - 1; k++) if (c.wrapSide[k] !== 0) phi += c.wrapAng[k];
    return phi;
  };
  const T1 = 1.5, T2 = T1 + 7, T3 = T2 + 3;
  let x0 = 0, z0 = 0;
  for (let s = 0; s * h < T3; s++) {
    const t = s * h;
    if (KG > 0 && kg < KG) { kg = Math.min(KG, kg + Math.max(5, KG) * h * 0.5); c.hang(N - 1, kg); }
    if (t >= T1 && c.held < 0) { c.grab(N - 1); x0 = c.x[3 * (N - 1)]; z0 = c.x[3 * (N - 1) + 2]; mouse = [...c.heldTarget]; }
    if (c.held >= 0) {
      if (t < T2) {
        const u = Math.min((t - T1) / (T2 - T1 - 1), 1), tt = t - T1;
        const a = Math.atan2(z0, x0) + 2 * Math.PI * TURNS * u;
        const r = RH + (1 - Math.min(tt / 1.5, 1)) * (Math.hypot(x0, z0) - RH);
        mouse = [r * Math.cos(a), HY, r * Math.sin(a)];
      } else if (s === Math.round(T2 / h)) {
        const ht = c.heldTarget, L = Math.hypot(ht[0], ht[2]);
        mouse = [ht[0] / L * PULL, HY, ht[2] / L * PULL];
      }
      const ht = c.heldTarget, d = [0, 1, 2].map((i) => mouse[i] - ht[i]);
      const len = Math.hypot(d[0], d[1], d[2]), f = Math.min(1, HAND_SPEED * h / (len || 1));
      c.heldTarget = [ht[0] + d[0] * f, ht[1] + d[1] * f, ht[2] + d[2] * f];
    }
    const pk0 = c.peak;
    c.step(h);
    if (trace && t >= trace[0] && t <= trace[1]) {
      let T = 0, k0 = 0;
      for (let k = 0; k < N - 1; k++) if (c.tension[k] > T) { T = c.tension[k]; k0 = k; }
      const o = 3 * k0;
      console.log(`  t ${t.toFixed(3)} Tmax ${T.toFixed(0)} N seg ${k0} at (${c.x[o].toFixed(3)}, ${c.x[o + 1].toFixed(3)}, ${c.x[o + 2].toFixed(3)}) ` +
        `L ${(c.segLen[k0] / c.L0[k0]).toFixed(4)} wrap ${c.wrapSide[k0]} hand ${(c.handForce()).toFixed(0)}`);
    }
    if (c.peak > pk0 + 50) steps.push(`t ${t.toFixed(2)}: peak ${pk0.toFixed(0)} -> ${c.peak.toFixed(0)} N`);
    if (s % 15 === 0) {
      let T = 0, k0 = 0;
      for (let k = 0; k < N - 1; k++) if (c.tension[k] > T) { T = c.tension[k]; k0 = k; }
      console.log(`t ${t.toFixed(2)} Tmax ${T.toFixed(0)} (seg ${k0}) peak ${c.peak.toFixed(0)} turn ${(turn() * 180 / Math.PI).toFixed(0)} deg ` +
        `T stake ${c.tension[0].toFixed(0)} T end ${c.tension[N - 2].toFixed(0)} hand ${c.handForce().toFixed(0)} N` +
        ` end (${c.x[3 * (N - 1)].toFixed(2)}, ${c.x[3 * (N - 1) + 1].toFixed(2)}, ${c.x[3 * (N - 1) + 2].toFixed(2)})${c.brokeAt >= 0 ? ' BROKE ' + c.brokeAt : ''}`);
    }
  }
  console.log(`${mat.key}: peak jumps:\n  ${steps.join('\n  ')}`);
}
