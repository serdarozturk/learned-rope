// Repeated drops on one rope, classic law against the learned one: the weight is lifted back to
// the same slack start (demo/rope/dropShape.ts) and let go again, the rope keeping its loading
// history. Per drop: peak anchor force, rebound of the weight, and the rope's stretch once the
// weight has settled (mean over the last 0.5 s).
//   node /tmp/e_redrop.mjs [kg] [rope length m] [fall m] [drops]
// env RD_ROPES (keys, default the four ropes, classic and learned), RD_HZ (default 240)
import { readFile } from 'node:fs/promises';
import { Chain } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';
import { MATERIALS } from '../demo/rope/materials';
import { dropShape } from '../demo/rope/dropShape';

const mats = [...MATERIALS, ...await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
})];
const kg = Number(process.argv[2] ?? 81), L = Number(process.argv[3] ?? 1);
const fall = Number(process.argv[4] ?? 0.5), drops = Number(process.argv[5] ?? 4);
const N = 81, top = 3.2, dt = 1 / Number(process.env.RD_HZ ?? 240);
const ROPES = (process.env.RD_ROPES ??
  'nylon,nylon_learned,polyester,polyester_learned,steel,steel_learned,shockcord,shockcord_learned').split(',');
const HOLD = 0.3, RUN = 3.0;

for (const key of ROPES) {
  const mat = mats.find((m) => m.key === key)!;
  const start = dropShape(0, top, L, fall, N);
  const c = new Chain(mat, start, 7);
  for (let k = 0; k < N - 1; k++) c.strength[k] = Infinity;   // peaks without breaking
  c.pin(0);
  c.hang(N - 1, kg);
  const row: string[] = [];
  for (let d = 0; d < drops; d++) {
    if (d > 0) c.place(start);   // lift the weight back: start shape, at rest, history kept
    c.pin(N - 1);
    let peak = 0, yLow = Infinity, yUp = -Infinity, low = false, tPeak = -1, sum = 0, cnt = 0;
    for (let s = 0; s * dt < HOLD + RUN; s++) {
      const t = s * dt;
      if (t >= HOLD && c.pinned[N - 1]) c.pin(N - 1, false);
      c.step(dt);
      if (t < HOLD) continue;
      if (c.tension[0] > peak) { peak = c.tension[0]; tPeak = t; }
      const y = c.x[3 * (N - 1) + 1];
      if (peak > 50 && t > tPeak) {
        if (!low) { if (y < yLow) yLow = y; else if (y > yLow + 1e-3) low = true; }
        else yUp = Math.max(yUp, y);
      }
      if (t > HOLD + RUN - 0.5) { sum += c.ropeLength() / L - 1; cnt++; }
    }
    const reb = Number.isFinite(yUp) ? `${((yUp - yLow) * 100).toFixed(0)} cm` : 'none';
    row.push(`#${d + 1} ${(peak / 1e3).toFixed(2)} kN, rebound ${reb}, stretch ${(100 * sum / cnt).toFixed(1)} %`);
  }
  console.log(`${key.padEnd(18)} ${row.join(' | ')}`);
}
