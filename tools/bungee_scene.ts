// The demo's bungee jump on the CPU chain (demo/rope/bungeeShape.ts): largest stretch, lowest
// point, peak load on the jumper (g) and the decay of the bounces, over body weights and bundles.
//   node /tmp/bungee.mjs [kg,kg,...] [cords] ; env: BS_HZ (60), BS_T (s, 12), BS_LOG
import { readFile } from 'node:fs/promises';
import { Chain, G } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';
import { BUNGEE, bungeeStart, leapPath, rigBungee } from '../demo/rope/bungeeShape';

const mat = (await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
})).find((m) => m.key === 'shockcord_learned')!;
const kgs = (process.argv[2] ?? '75').split(',').map(Number), cords = Number(process.argv[3] ?? 40);
const HZ = Number(process.env.BS_HZ ?? 60), T = Number(process.env.BS_T ?? 12), dt = 1 / HZ;

for (const kg of kgs) {
  const t0 = performance.now();
  const c = new Chain(mat, bungeeStart(), 5), e = c.n - 1;
  rigBungee(c, kg, cords);
  c.grab(e);
  let peak = 0, low = Infinity, tLow = 0, emax = 0, Tstand = 0;
  const turns: string[] = [];
  let yPrev = c.x[3 * e + 1], up = false;
  for (let s = 0; s * dt < T; s++) {
    const t = s * dt - BUNGEE.hold;
    if (c.held >= 0) {
      if (t > BUNGEE.push) c.release(); else c.heldTarget = leapPath(t + dt);
    }
    c.step(dt);
    const y = c.x[3 * e + 1], F = c.tension[e - 1];
    if (t < 0) Tstand = Math.max(Tstand, F);
    if (t > BUNGEE.push) {
      peak = Math.max(peak, F);
      if (y < low) { low = y; tLow = t; }
      if (y > yPrev !== up) { turns.push(`${yPrev.toFixed(1)}@${t.toFixed(1)}`); up = !up; }
    }
    for (let k = 0; k < e; k++) emax = Math.max(emax, c.epsMax[k]);
    yPrev = y;
    if (process.env.BS_LOG && s % Math.round(HZ / 5) === 0) {
      console.log(`${t.toFixed(2)} s  ring ${c.x[3 * e].toFixed(2)} ${y.toFixed(2)}  length ${c.ropeLength().toFixed(2)}  F ${(F * cords / 1e3).toFixed(2)} kN`);
    }
  }
  console.log(`${kg} kg on ${cords} cords (${(kg / cords).toFixed(2)} kg each), ${HZ} Hz: largest strain ${(100 * emax).toFixed(0)} %` +
    ` (trained ${(100 * mat.trainedStrain!).toFixed(0)}), lowest ring ${low.toFixed(1)} m at ${tLow.toFixed(2)} s, ` +
    `peak ${(peak * cords / 1e3).toFixed(2)} kN = ${(peak * cords / (kg * G)).toFixed(2)} g, broke ${c.brokeAt}, standing ${Tstand.toFixed(1)} N/cord` +
    `\n   turning heights ${turns.slice(0, 9).join(' ')}   [${((performance.now() - t0) / 1e3).toFixed(1)} s]`);
}
