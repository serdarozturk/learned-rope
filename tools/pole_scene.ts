// The demo's pole scene on the CPU chain: a 3 m rope on the ground, tied to a stake; the hand
// (8 m/s at most) takes its free end, carries it round the pole at radius RH for TURNS turns at
// 0.5 m height, then pulls it away from the pole. Prints, every 0.25 s, the largest tension (and
// its segment), the peak, the turn on the pole and the tensions on its two sides, and the hand
// force.
//   node /tmp/pole_scene.mjs [material filter] [turns] [radius] [pull distance]
//   env: PS_TRACE=t0,t1 (every substep's largest tension between t0 and t1 s), PS_KG (a weight
//   on the free end, default none), PS_HAND (hand speed, m/s), PS_MU (pole friction), PS_T1
//   (grab time, s; default 1.5), PS_RELEASE (let go this many s after the pull starts),
//   PS_DUMP=t,... (every segment's tension at these times; w wrapped, s stuck, l sliding),
//   PS_SEED (the segments' strength draw), PS_GRAB (the node the hand takes; default the end),
//   PS_GAP (distance the rope keeps from itself, in diameters; 0: passes through; default 1),
//   PS_WRAP=i0,i1 (with PS_TRACE: nodes i0..i1 round the pole and their segments' wrap state)
import { readFile } from 'node:fs/promises';
import { type Bar, Chain, closest } from '../demo/rope/chain';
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
const SEED = Number(process.env.PS_SEED ?? 1);
const RELEASE = process.env.PS_RELEASE ? Number(process.env.PS_RELEASE) : -1;   // s after the pull starts
const N = 81, LEN = 3.0, h = 1 / 60, HY = 0.5, STAKE = [-1.0, 0.25];
const GRAB = Number(process.env.PS_GRAB ?? N - 1);   // the node the hand takes
const POLE: Bar = { x: 0, y: 0, r: 0.05, z0: 0, z1: 1.2, mu: Number(process.env.PS_MU ?? 0.25), vertical: true };

for (const mat of learned.filter((m) => m.key.includes(only))) {
  const rr = mat.diameter / 2;
  const c = new Chain(mat, Array.from({ length: N }, (_, i) => [STAKE[0] + i * LEN / (N - 1), rr + 0.002, STAKE[1]]), SEED);
  c.addBar(POLE); c.pin(0);
  const GAP = Number(process.env.PS_GAP ?? 1), gap = (GAP || 1) * mat.diameter;
  c.selfGap = gap;
  const skip = c.selfSkip(), near = [0, 0, 0, 0, 0];
  let dMin = Infinity, below = 0, frames = 0, ms = 0;
  c.selfGap = GAP * mat.diameter;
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
    return phi;   // (a wrapped segment's arc is in its chords' turn already: the demo's measure)
  };
  const T1 = Number(process.env.PS_T1 ?? 1.5), T2 = T1 + 7, T3 = T2 + 3 + (RELEASE >= 0 ? RELEASE : 0);
  let x0 = 0, z0 = 0;
  for (let s = 0; s * h < T3; s++) {
    const t = s * h;
    if (RELEASE >= 0 && c.held >= 0 && t >= T2 + RELEASE) {
      console.log(`  release at t ${t.toFixed(2)}: hand ${c.handForce().toFixed(0)} N, turn ${(turn() * 180 / Math.PI).toFixed(0)} deg`);
      c.release();
    }
    if (KG > 0 && kg < KG) { kg = Math.min(KG, kg + Math.max(5, KG) * h * 0.5); c.hang(N - 1, kg); }
    if (t >= T1 && t < T2 && c.held < 0) { c.grab(GRAB); x0 = c.x[3 * GRAB]; z0 = c.x[3 * GRAB + 2]; mouse = [...c.heldTarget]; }
    if (c.held >= 0 && (RELEASE < 0 || t < T2 + RELEASE)) {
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
    const ms0 = performance.now();
    c.step(h);
    ms += performance.now() - ms0; frames++;
    // the rope's nearest approach to itself (between chords; turns on the pole along it)
    let dn = Infinity;
    for (let i = 0; i < N - 1; i++) for (let j = i + skip; j < N - 1; j++) {
      closest(c.x, 3 * i, 3 * j, near);
      dn = Math.min(dn, Math.hypot(near[2], near[3], near[4]));
    }
    dMin = Math.min(dMin, dn); if (dn < 0.8 * gap) below++;
    if (process.env.PS_DUMP && process.env.PS_DUMP.split(',').some((d) => Math.abs(Number(d) - t) < h / 2)) {
      const cc = c as any;
      console.log(`  DUMP t ${t.toFixed(2)} T: ${Array.from(c.tension as Float64Array).map((T, k) => `${k}:${T.toFixed(0)}${cc.wrapSide[k] ? 'w' : ''}${cc.cState[k] === 2 ? 's' : cc.cState[k] ? 'l' : ''}`).join(' ')}`);
    }
    if (process.env.PS_WRAP && trace && t >= trace[0] && t <= trace[1]) {
      const cc = c as any, [i0, i1] = process.env.PS_WRAP.split(',').map(Number), parts: string[] = [];
      for (let i = i0; i <= i1; i++) {
        const o = 3 * i;
        parts.push(`${i}: r ${Math.hypot(c.x[o], c.x[o + 2]).toFixed(4)} a ${Math.atan2(c.x[o + 2], c.x[o]).toFixed(2)} y ${c.x[o + 1].toFixed(3)}` +
          (i < i1 ? ` | s${i} w ${cc.wrapSide[i]} phi ${cc.wrapPhi[i].toFixed(2)} th ${cc.wrapAng[i].toFixed(2)} L ${(c.segLen[i] / c.L0[i]).toFixed(3)}` : ''));
      }
      console.log(`  W t ${t.toFixed(3)} held ${c.held} ${parts.join(' || ')}`);
    }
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
  console.log(`${mat.key}: rope to itself: nearest ${(dMin / gap).toFixed(2)} gap, below 0.8 in ${(100 * below / frames).toFixed(0)} % of the frames; peak ${c.peak.toFixed(0)} N, ` +
    `turn ${(turn() * 180 / Math.PI).toFixed(0)} deg${c.brokeAt >= 0 ? ' BROKE' : ''}; ${(ms / frames).toFixed(2)} ms/frame`);
  console.log(`${mat.key}: peak jumps:\n  ${steps.join('\n  ')}`);
}
