// Does a rope come to rest? The rope is taken by its free end, wound round the pole, let go, and
// watched while it lies on the ground and round the pole. Printed per second after the release: the
// fastest node (max over the second, and where), the highest hop of a node that was on the ground,
// and the kinetic energy. A rope at rest reads millimetres per second.
//   node bundle.mjs [material filter] [turns] [seconds watched]
// env RT_GAP (distance kept from itself in drawn thicknesses, default 1; 0 = off), RT_SEED,
// RT_OFF (comma list: bend, fric: switch a part off after the release, to find what drives it)
import { readFile } from 'node:fs/promises';
import { Chain, type Bar } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';

const mats = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
const only = process.argv[2] ?? 'nylon', TURNS = Number(process.argv[3] ?? 2.5), WATCH = Number(process.argv[4] ?? 6);
const N = 81, LEN = 3, h = 1 / 60, HY = 0.5, STAKE = [-1, 0.25], OFF = (process.env.RT_OFF ?? '').split(',');
const POLE: Bar = { x: 0, y: 0, r: 0.05, z0: 0, z1: 1.2, mu: 0.25, vertical: true };
for (const mat of mats.filter((m) => m.key.includes(only))) {
  const c = new Chain(mat, Array.from({ length: N }, (_, i) => [STAKE[0] + i * LEN / (N - 1), mat.diameter / 2 + 0.002, STAKE[1]]), Number(process.env.RT_SEED ?? 1)) as any;
  c.addBar(POLE); c.pin(0);
  c.selfGap = Number(process.env.RT_GAP ?? 1) * 2 * Math.max(mat.diameter, 0.006);
  const drive = 1.5 + 0.9 * TURNS;
  c.grab(N - 1);
  const x0 = c.x[3 * N - 3], z0 = c.x[3 * N - 1], a0 = Math.atan2(z0, x0), r0 = Math.hypot(x0, z0);
  for (let s = 0; s * h < drive + 1; s++) {
    const t = s * h, a = a0 + 2 * Math.PI * TURNS * Math.min(t / drive, 1), r = 0.45 + (1 - Math.min(t / 1.5, 1)) * (r0 - 0.45);
    const m = t < drive ? [r * Math.cos(a), HY, r * Math.sin(a)] : [1.2 * Math.cos(a), HY, 1.2 * Math.sin(a)];
    const q = c.heldTarget, d = [0, 1, 2].map((i) => m[i] - q[i]), f = Math.min(1, 8 * h / (Math.hypot(d[0], d[1], d[2]) || 1));
    c.heldTarget = [q[0] + d[0] * f, q[1] + d[1] * f, q[2] + d[2] * f];
    c.step(h);
  }
  c.release();
  const rows: string[] = [];
  for (let sec = 0; sec < WATCH; sec++) {
    if (sec === 2) { if (OFF.includes('bend')) c.bendOn = false; if (OFF.includes('fric')) c.groundFriction = 0; if (OFF.includes('self')) c.selfGap = 0; if (OFF.includes('bar')) c.bars.length = 0; }
    let vm = 0, at = 0, hop = 0, ke = 0, tMax = 0, mean = 0; const y0 = Float64Array.from(c.x);
    for (let s = 0; s < 60; s++) {
      c.step(h);
      for (let i = 1; i < N; i++) {
        const v = Math.hypot(c.v[3 * i], c.v[3 * i + 1], c.v[3 * i + 2]);
        mean += v / 60 / (N - 1);
        if (v > vm) { vm = v; at = i; }
        ke += 0.5 * c.mass[i] * v * v / 60;
        if (y0[3 * i + 1] < 0.02) hop = Math.max(hop, c.x[3 * i + 1] - y0[3 * i + 1]);
      }
      for (const T of c.tension) tMax = Math.max(tMax, T);
    }
    const o = 3 * at;
    rows.push(`  ${sec + 1} s: fastest ${vm.toFixed(3)} m/s (node ${at}, r ${Math.hypot(c.x[o], c.x[o + 2]).toFixed(3)} y ${c.x[o + 1].toFixed(3)}), mean ${(1e3 * mean).toFixed(1)} mm/s, hop ${(1e3 * hop).toFixed(1)} mm, KE ${(1e3 * ke).toFixed(3)} mJ, T ${tMax.toFixed(0)} N`);
  }
  console.log(`${mat.key} turns ${TURNS} gap ${(1e3 * c.selfGap).toFixed(0)} mm${process.env.RT_OFF ? ' off after 2 s: ' + process.env.RT_OFF : ''}\n${rows.join('\n')}`);
}
