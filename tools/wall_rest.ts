// How the wall scene's ropes come to rest after the catch, and what a step costs meanwhile (CPU chain).
//   node wall_rest.mjs [rope] [kg] [seconds] [seed] [nodes]
import { readFile } from 'node:fs/promises';
import { loadLearnedMaterials } from '../demo/rope/learned';
import { WALL_DT, WALL, wallRope } from '../demo/wall/setup';

const mats = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
const [key = 'steel', kg = '50', T = '10', seed = '1'] = process.argv.slice(2);
const FINE = Number(process.env.WR_FINE ?? 1);          // steps finer by this
const mat = mats.find((m) => m.key === `${key}_learned`)!;
while (mat.warm?.());
const c = wallRope(mat, Number(kg), Number(seed)), M = WALL.nodes - 1, out: string[] = [];
if (process.env.WR_HOLD) c.strength.fill(1e9);      // does not break
let ms = 0, n = 0, lo = Infinity, hi = 0, v2 = 0, side = 0;
for (let s = 0; s * WALL_DT < Number(T); s++) {
  if (s === 48) c.pin(M, false);
  const t0 = performance.now();
  if (FINE > 1) for (let i = 0; i < FINE; i++) c.step(WALL_DT / FINE); else c.step(WALL_DT);
  ms += performance.now() - t0; n++;
  const Tk = Math.max(...Array.from(c.tension));
  lo = Math.min(lo, Tk); hi = Math.max(hi, Tk);
  for (let i = 1; i < M; i++) { v2 += c.v[3 * i] ** 2 + c.v[3 * i + 1] ** 2 + c.v[3 * i + 2] ** 2; side = Math.max(side, Math.hypot(c.v[3 * i], c.v[3 * i + 2])); }
  if ((s + 1) % 240 === 0) {
    out.push(`${((s + 1) / 240).toFixed(0)} s: ${(ms / n).toFixed(2)} ms, T ${(lo / 1e3).toFixed(2)}..${(hi / 1e3).toFixed(2)} kN, rms v ${(1e3 * Math.sqrt(v2 / n / (M - 1))).toFixed(0)} mm/s, sideways up to ${(1e3 * side).toFixed(0)}, weight ${(1e3 * Math.hypot(c.v[3 * M], c.v[3 * M + 1], c.v[3 * M + 2])).toFixed(0)}`);
    ms = n = hi = v2 = side = 0; lo = Infinity;
  }
}
if (process.env.WR_WAVE) {     // the last motion, substep by substep: velocities (mm/s) of a few nodes, tensions (N) along the rope
  const S = c.substeps; c.substeps = 1;
  for (let i = 0; i < 40; i++) {
    c.step(WALL_DT / S);
    out.push([5, 14, 15, 16, 25].map((q) => `${(1e3 * c.v[3 * q]).toFixed(0)},${(1e3 * c.v[3 * q + 1]).toFixed(0)},${(1e3 * c.v[3 * q + 2]).toFixed(0)}`).join('  ') + ' | T ' + [0, 7, 14, 15, 22, 29].map((k) => c.tension[k].toFixed(0)).join(' ') + ` | weight vy ${(1e3 * c.v[3 * M + 1]).toFixed(1)}`);
  }
  out.push('eps max ' + Math.max(...Array.from(c.epsMax)).toFixed(4));
}
console.log(`${key} ${kg} kg seed ${seed}${c.brokeAt >= 0 ? ' BROKE' : ''}\n` + out.join('\n'));
