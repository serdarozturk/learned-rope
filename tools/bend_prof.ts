// Cost of the bending term: the steel drop of tools/drop_test.ts (80 kg caught after 0.05 m on
// 2.6 m, steps of 1/600 s) with and without it: time per step and network calls.
import { readFile } from 'node:fs/promises';
import { Chain, G } from '../demo/rope/chain';
import { learnedStats, loadLearnedMaterials } from '../demo/rope/learned';

const mats = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
const mat = mats.find((m) => m.key === (process.argv[2] ?? 'steel_learned'))!;
const fall = Number(process.argv[3] ?? 0.05);
for (const on of [false, true]) {
  const N = 81, L = 2.6;
  const c = new Chain(mat, Array.from({ length: N }, (_, i) => [0, 20 - L * i / (N - 1), 0]), 7);
  c.pin(0); c.hang(N - 1, 80); c.groundFriction = 0; c.bendOn = on;
  const v0 = Math.sqrt(2 * G * fall);
  for (let i = 0; i < N; i++) c.v[3 * i + 1] = -v0 * (i / (N - 1));
  const t0 = performance.now();
  let steps = 0, last = t0;
  for (; steps < 600; steps++) {
    const s0 = { ...learnedStats() };
    c.step(1 / 600);
    const now = performance.now(), s1 = learnedStats();
    if (now - last > 200 || steps % 100 === 0 || (steps >= 18 && steps <= 24)) {
      console.log(`  bend ${on} step ${steps}: ${(now - last).toFixed(1)} ms, calls ${s1.calls - s0.calls} (first ${s1.firstBuilds - s0.firstBuilds}, unload ${s1.unloadBuilds - s0.unloadBuilds}), T0 ${(c.tension[0] / 1e3).toFixed(2)} kN, min strain ${Math.min(...Array.from({ length: N - 1 }, (_, k) => c.dist(k, k + 1) / c.L0[k] - 1)).toExponential(2)}`);
    }
    last = now;
    if (now - t0 > 60000) break;
  }
  console.log(`bend ${on}: ${steps} steps, ${((performance.now() - t0) / steps).toFixed(2)} ms/step; peak ${(c.peak / 1e3).toFixed(2)} kN`);
}
