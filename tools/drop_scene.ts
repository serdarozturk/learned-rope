// The demo's drop scene on the CPU chain: a weight released from the slack start shape
// (demo/rope/dropShape.ts) against the validated drop set-up of demo/gpuCheck.ts (rope hanging
// straight, the weight given the catch speed sqrt(2 g fall)). Peak anchor force with unbreakable
// segments, and whether the rope breaks with its real strengths.
//   node /tmp/e_drop_scene.mjs [kg] [rope length m] [fall m ...]
import { readFile } from 'node:fs/promises';
import { Chain, G } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';
import { dropShape } from '../demo/rope/dropShape';

const mats = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
const kg = Number(process.argv[2] ?? 80), L = Number(process.argv[3] ?? 1);
const falls = process.argv.slice(4).map(Number);
const N = 81, top = 3.2, dt = 1 / Number(process.env.DS_HZ ?? 600);   // the demo steps at 60 Hz
const ROPES = (process.env.DS_ROPES ?? 'nylon_learned,polyester_learned,steel_learned,shockcord_learned').split(',');

function run(key: string, fall: number, slack: boolean, breakable: boolean) {
  const mat = mats.find((m) => m.key === key)!;
  const pts = slack ? dropShape(0, top, L, fall, N) : Array.from({ length: N }, (_, i) => [0, top - (L * i) / (N - 1), 0]);
  const c = new Chain(mat, pts, 7);
  c.pin(0);
  c.hang(N - 1, kg);
  if (!breakable) for (let k = 0; k < N - 1; k++) c.strength[k] = Infinity;
  if (slack) c.pin(N - 1);
  else { const v0 = Math.sqrt(2 * G * fall); for (let i = 0; i < N; i++) c.v[3 * i + 1] = -v0 * (i / (N - 1)); }
  let peak = 0, tPeak = 0;
  const t0 = slack ? 0.8 : 0;   // the scene holds the weight for 0.8 s
  for (let s = 0; s * dt < t0 + 2.5; s++) {
    if (slack && s * dt >= t0 && c.pinned[N - 1]) c.pin(N - 1, false);
    c.step(dt);
    if (s * dt >= t0 && c.tension[0] > peak) { peak = c.tension[0]; tPeak = s * dt - t0; }
  }
  return { peak: Math.max(peak, c.peak), tPeak, broke: c.brokeAt, mbl: mat.mbl };
}

for (const fall of falls.length ? falls : [0.25, 0.5, 1.0]) {
  console.log(`== ${kg} kg, rope ${L} m, free fall ${fall} m (fall factor ${(fall / L).toFixed(2)})`);
  for (const key of ROPES) {
    const a = run(key, fall, true, false), b = run(key, fall, false, false), c = run(key, fall, true, true);
    console.log(`${key.padEnd(18)} peak slack ${(a.peak / 1e3).toFixed(2)} kN @${(a.tPeak * 1e3).toFixed(0)} ms, ` +
      `catch-speed ${(b.peak / 1e3).toFixed(2)} kN; MBL ${(a.mbl / 1e3).toFixed(2)}; with strengths: ${c.broke >= 0 ? `broke (seg ${c.broke}, peak ${(c.peak / 1e3).toFixed(2)})` : 'held'}`);
  }
}
