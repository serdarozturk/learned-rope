// The rope against itself (Chain.selfContacts) on the CPU chain. Per case: the smallest distance
// between any two parts of the rope over the run in units of the gap it should keep, the time share
// below 0.9 and 0.5 of it, crossings (parts that went through each other), the peak tension, breaks,
// the fastest node at the end and the time per frame, with the contact off and on.
//   pile:  a rope hanging straight, let go above the ground: it falls into a heap
//   swing: a rope's free end thrown across its own hanging part
//   node bundle.mjs [material filter] [cases] [gap factor on the diameter]
import { readFile } from 'node:fs/promises';
import { Chain, closest } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';

const mats = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
const only = process.argv[2] ?? '', cases = (process.argv[3] ?? 'pile,swing').split(',');
const GF = Number(process.argv[4] ?? 1), N = 81, h = 1 / 60;

export function measure(c: Chain, gap: number, side: Map<number, number[]>) {
  const m = c.n - 1, skip = c.selfSkip(), o = [0, 0, 0, 0, 0];
  let dMin = Infinity, cross = 0;
  for (let i = 0; i < m; i++) for (let j = i + skip; j < m; j++) {
    if (c.broken[i] || c.broken[j]) continue;
    closest(c.x, 3 * i, 3 * j, o);
    const d = Math.hypot(o[2], o[3], o[4]), key = i * 1000 + j;
    if (d < dMin) dMin = d;
    if (d < 4 * gap && o[0] > 0 && o[0] < 1 && o[1] > 0 && o[1] < 1) {
      const q = side.get(key);
      if (q && q[0] * o[2] + q[1] * o[3] + q[2] * o[4] < -0.5 * Math.hypot(q[0], q[1], q[2]) * d) cross++;
      side.set(key, [o[2], o[3], o[4]]);
    } else side.delete(key);
  }
  return [dMin, cross];
}

for (const mat of mats.filter((q) => q.key.includes(only))) for (const cs of cases) for (const on of [false, true]) {
  const L = 2, rr = mat.diameter / 2;
  const pts = Array.from({ length: N }, (_, i) => {
    const u = i / (N - 1), th = 2 * Math.PI * u;
    return cs === 'pile' ? [0.02 * Math.sin(3 * th), 0.05 + L * (1 - u), 0.02 * Math.cos(2 * th)]
      : u < 0.5 ? [0, 2.5 - L * u, 0] : [L * (u - 0.5), 1.5, 0.02];
  });
  const c = new Chain(mat, pts, 3);
  const gap = GF * mat.diameter;
  c.selfGap = gap;
  const skipGap = c.selfSkip();
  if (cs === 'swing') { c.pin(0); for (let i = 41; i < N; i++) c.v[3 * i] = -8 * (i - 40) / 40; }
  if (!on) c.selfGap = 0;
  let dMin = Infinity, b9 = 0, b5 = 0, cross = 0, ms = 0;
  const side = new Map<number, number[]>(), T = 5;
  for (let s = 0; s < T / h; s++) {
    const t0 = performance.now(); c.step(h); ms += performance.now() - t0;
    const keep = c.selfGap; c.selfGap = gap;
    const [d, cr] = measure(c, gap, side); c.selfGap = keep;
    dMin = Math.min(dMin, d); cross += cr;
    if (d < 0.9 * gap) b9++; if (d < 0.5 * gap) b5++;
  }
  let v = 0;
  for (let i = 0; i < N; i++) v = Math.max(v, Math.hypot(c.v[3 * i], c.v[3 * i + 1], c.v[3 * i + 2]));
  console.log(`${mat.key.padEnd(18)} d ${(mat.diameter * 1e3).toFixed(1)} mm skip ${skipGap} ${cs.padEnd(5)} contact ${on ? 'on ' : 'off'}: nearest ${(dMin / gap).toFixed(2)} gap, frames < 0.9: ${(100 * b9 * h / T).toFixed(0)} %, < 0.5: ${(100 * b5 * h / T).toFixed(0)} %, ` +
    `crossings ${cross}, peak ${c.peak.toFixed(0)} N${c.brokeAt >= 0 ? ' BROKE' : ''}, end speed ${v.toFixed(3)} m/s, ${(ms * h / T).toFixed(2)} ms/frame`);
}
