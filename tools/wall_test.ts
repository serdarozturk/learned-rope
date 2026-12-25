// The wall scene on the CPU chain: many ropes of one product, each with its own random strength, catch the
// same weight. Does a chain with fewer nodes catch it with the same peak and break as often?
//   node wall_test.mjs peak|break [rope] [kg] [fall m] [nodes,nodes,...] [ropes] [drops]
import { readFile } from 'node:fs/promises';
import { Chain } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';
import { dropShape } from '../demo/rope/dropShape';

const mats = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
const [mode = 'peak', key = 'nylon', kgs = '81', falls = '0.5', nodes = '21,31,41', ropes = '32', drops = '1'] = process.argv.slice(2);
const mat = mats.find((m) => m.key === `${key}_learned`)!;
const L = 1, top = 3.2, dt = 1 / 240, HOLD = 0.4, SHOW = Number(process.env.WT_T ?? 1);

for (const n of nodes.split(',').map(Number)) {
  for (const kg of kgs.split(',').map(Number)) {
    const start = dropShape(0, top, L, Number(falls), n);
    const R = mode === 'peak' ? 1 : Number(ropes), at: number[] = [], peaks: number[] = [], per: number[] = [];
    let ms = 0, steps = 0;
    for (let q = 0; q < R; q++) {
      const c = new Chain(mat, start, 1 + q);
      if (mode === 'peak') c.strength.fill(Infinity);
      c.pin(0); c.hang(n - 1, kg);
      for (let d = 0; d < Number(drops) && c.brokeAt < 0; d++) {
        if (d) c.place(start);
        c.pin(n - 1);
        const t0 = performance.now();
        for (let s = 0; s * dt < HOLD + SHOW && c.brokeAt < 0; s++) {
          if (s * dt >= HOLD && c.pinned[n - 1]) c.pin(n - 1, false);
          c.step(dt); steps++;
        }
        ms += performance.now() - t0;
        if (mode === 'peak') peaks.push(c.peak);
        if (c.brokeAt >= 0) { at.push(c.peakBeforeBreak); per[d] = (per[d] ?? 0) + 1; }
      }
    }
    const f = (a: number[]) => a.map((v) => (v / 1e3).toFixed(2)).join(' ');
    console.log(`${key} ${n} nodes, ${kg} kg, ${falls} m: ` + (mode === 'peak' ? `peaks ${f(peaks)} kN (MBL ${(mat.mbl / 1e3).toFixed(2)})`
      : `${at.length} of ${R} broke (per drop ${Array.from(per, (v) => v ?? 0).join(' ')}), at ${f(at.sort((a, b) => a - b))} kN`) + `; ${(ms / steps).toFixed(2)} ms per step of 24`);
  }
}
