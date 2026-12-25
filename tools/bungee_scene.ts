// The demo's bungee jump on the CPU (demo/rope/bungeeSim.ts): largest stretch, lowest point, peak
// load on the jumper (g), the decay of the bounces and the break, over body weights and bundles.
//   node /tmp/bungee.mjs [kg,kg,...] [cords] ; env: BS_ROPE (shockcord; nylon, polyester, steel), BS_FINE, BS_HZ (60), BS_T (s, 12), BS_SEED, BS_LOG
import { readFile } from 'node:fs/promises';
import { loadLearnedMaterials } from '../demo/rope/learned';
import { BUNGEE } from '../demo/rope/bungeeShape';
import { BungeeSim, lockedCord } from '../demo/rope/bungeeSim';

const rope = process.env.BS_ROPE ?? 'shockcord';
const base = (await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
})).find((m) => m.key === `${rope}_learned`)!;
const mat = rope === 'shockcord' ? lockedCord(base) : base;
const kgs = (process.argv[2] ?? '75').split(',').map(Number), cords = Number(process.argv[3] ?? 40);
const HZ = Number(process.env.BS_HZ ?? 60), T = Number(process.env.BS_T ?? 12), dt = 1 / HZ;

for (const kg of kgs) {
  const t0 = performance.now();
  const s = new BungeeSim(mat, kg, cords, Number(process.env.BS_SEED ?? 5)), c = s.chain, e = c.n - 1;
  if (process.env.BS_FINE) [s.fine, s.fineSub] = process.env.BS_FINE.split('x').map(Number);
  let peak = 0, low = Infinity, tLow = 0, vMax = 0, broke = '', slow = 0;
  const turns: string[] = [];
  let yPrev = c.x[3 * e + 1], up = false;
  for (let i = 0; i * dt < T; i++) {
    const w0 = performance.now();
    s.step(dt);
    slow = Math.max(slow, performance.now() - w0);
    const y = c.x[3 * e + 1];
    if (!s.held) {
      peak = s.peak; vMax = Math.max(vMax, Math.abs(y - yPrev) / dt);
      if (y < low) { low = y; tLow = s.t; }
      if (s.t > 0.8 && y > yPrev !== up) { turns.push(`${yPrev.toFixed(1)}@${s.t.toFixed(1)}`); up = !up; }
    }
    if (c.brokeAt >= 0 && !broke) broke = `segment ${c.brokeAt} at ${s.t.toFixed(2)} s, ring ${y.toFixed(1)} m`;
    yPrev = y;
    if (y < 0) break;
    if (process.env.BS_LOG && i % Math.round(HZ / 5) === 0) {
      console.log(`${s.t.toFixed(2)} s  ring ${c.x[3 * e].toFixed(2)} ${y.toFixed(2)}  length ${c.ropeLength().toFixed(2)}  F ${(s.force / 1e3).toFixed(2)} kN`);
    }
  }
  console.log(`${kg} kg on ${cords} ${rope} (${(kg / cords).toFixed(2)} kg each, up to ${(c.peak / 1e3).toFixed(2)} kN of ${(mat.mbl / 1e3).toFixed(2)}), ${HZ} Hz: strain ${(100 * s.emax).toFixed(0)} %` +
    ` (trained ${(100 * mat.trainedStrain!).toFixed(0)}), lowest ring ${low.toFixed(1)} m at ${tLow.toFixed(2)} s, ` +
    `peak ${(peak / 1e3).toFixed(2)} kN = ${(peak / (kg * 9.81)).toFixed(2)} g, ${(vMax * 3.6).toFixed(0)} km/h, ${broke ? 'BROKE ' + broke : 'held'}` +
    `\n   turns ${turns.slice(0, 12).join(' ')}   [${((performance.now() - t0) / 1e3).toFixed(1)} s for ${(s.t + BUNGEE.hold).toFixed(1)}, slowest step ${slow.toFixed(0)} ms]`);
}
