// Drop test on the chain preview solver (headless): a mass falls `fall` metres, then a rope of
// length L catches it. Reports the anchor force over time, its peak and when it happens, the
// largest elongation, and the energy balance against the quasi-static first-loading curve.
//
//   npx esbuild tools/drop_test.ts --bundle --platform=node --format=esm --outfile=/tmp/drop.mjs \
//     --define:import.meta.env.BASE_URL='"/"' && node /tmp/drop.mjs [material] [kg] [fall] [L] [massScale]
import { readFile } from 'node:fs/promises';
import { Chain, G } from '../demo/rope/chain';
import { MATERIALS, RopeMaterial } from '../demo/rope/materials';
import { loadLearnedMaterials } from '../demo/rope/learned';

const [key = 'nylon_learned', kgS = '80', fallS = '4.6', LS = '2.6', msS = '4', timeS = 'time', durS = '1.5'] = process.argv.slice(2);
const duration = Number(durS);
const kg = Number(kgS), fall = Number(fallS), L = Number(LS), massScale = Number(msS);
// run from the repository root (the bundle itself may live elsewhere)
const learned = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
const found: RopeMaterial | undefined = [...MATERIALS, ...learned].find((m) => m.key === key);
if (!found) throw new Error(`unknown material ${key}`);
// 'notime' leaves out the rate and creep terms
const mat: RopeMaterial = timeS === 'notime' ? { ...found, time: undefined } : found;

const N = 81, top = 20;
const pts = Array.from({ length: N }, (_, i) => [0, top - (L * i) / (N - 1), 0]);
const chain = new Chain(mat, pts, 7);
chain.pin(0);
chain.hang(N - 1, kg);
if (msS !== 'default') chain.massScale = massScale;
if (process.env.NOCACHE) chain.useLawCache = false;   // lagged secant, law evaluated directly
if (process.env.ITER) chain.iterations = Number(process.env.ITER);
if (process.env.SUB) chain.substeps = Number(process.env.SUB);
chain.groundFriction = 0;
for (let k = 0; k < N - 1; k++) chain.strength[k] = Infinity;   // report the force even past the break load
// the rope becomes taut as the mass passes: velocity from 0 at the anchor to v0 at the mass
const v0 = Math.sqrt(2 * G * fall);
for (let i = 0; i < N; i++) chain.v[3 * i + 1] = -v0 * (i / (N - 1));

// quasi-static energy balance: L * int_0^e F de = m g (fall + L e)
let e = 0, W = 0;
const de = 1e-5;
while (W < kg * G * (fall + L * e) && e < 5) { W += L * mat.tension(e + de / 2) * de; e += de; }
const fStatic = mat.tension(e);

const dt = 1 / 600;
let peak = 0, tPeak = 0, yMax = 0, t = 0;
const series: string[] = [];
const yStart = chain.x[3 * (N - 1) + 1];
let rebound = -Infinity, passedPeak = false, yAtTurn = 0, rateMax = 0;
for (let s = 0; s < duration / dt; s++) {
  chain.step(dt);
  t += dt;
  const T = chain.tension[0];
  for (let k = 0; k < N - 1; k++) rateMax = Math.max(rateMax, chain.rate[k]);
  const y = yStart - chain.x[3 * (N - 1) + 1];   // drop of the mass since the catch
  if (T > peak) { peak = T; tPeak = t; }
  if (y > yMax) yMax = y;
  // after the lowest point: how high the mass comes back (rebound, metres above the lowest point)
  if (y < yMax - 1e-4) { passedPeak = true; }
  if (passedPeak) { rebound = Math.max(rebound, yMax - y); yAtTurn = y; }
  if (process.env.TRACE && t > 0.22 && t < 0.25) console.log(`  ${(t * 1e3).toFixed(1)} ms ${(T / 1e3).toFixed(3)} kN ${(y * 1e3).toFixed(3)} mm`);
  if (s % 30 === 0) series.push(`${t.toFixed(3)} ${(T / 1e3).toFixed(2)} ${y.toFixed(3)}`);
}
void yAtTurn;
const Ein = kg * G * (fall + yMax);
// energy left after the first catch: the mass rises `rebound` above its lowest point, i.e.
// m g rebound of the energy is given back (of m g (fall + yMax) taken in)
console.log(`${mat.label}: ${kg} kg, fall ${fall} m, rope ${L} m (f ${(fall / L).toFixed(2)}), massScale ${massScale}, mbl ${(mat.mbl / 1e3).toFixed(1)} kN, time effects ${mat.time ? 'on' : 'off'}`);
console.log(`peak anchor force ${(peak / 1e3).toFixed(2)} kN at ${(tPeak * 1e3).toFixed(0)} ms after the catch; largest drop ${yMax.toFixed(3)} m (${(100 * yMax / L).toFixed(1)} %)`);
if (mat.time) console.log(`largest strain rate ${rateMax.toFixed(2)} /s`);
console.log(`quasi-static energy balance (no rate effect): ${(fStatic / 1e3).toFixed(2)} kN at ${(100 * e).toFixed(1)} % (${(L * e).toFixed(3)} m)`);
console.log(`rebound ${rebound.toFixed(3)} m above the lowest point: returns ${(100 * kg * G * rebound / Ein).toFixed(0)} % of the energy, loses ${(100 - 100 * kg * G * rebound / Ein).toFixed(0)} %`);
if (mat.time) {
  let c = 0, f = 0;
  for (let k = 0; k < N - 1; k++) { c += chain.creep[k] / (N - 1); f = Math.max(f, chain.rateFactor[k]); }
  console.log(`after ${duration} s: largest rate factor ${f.toFixed(3)}`);
  const yEnd = yStart - chain.x[3 * (N - 1) + 1];
  console.log(`after ${duration} s: mean creep strain ${(100 * c).toFixed(3)} %, drop ${yEnd.toFixed(4)} m, tension ${(chain.tension[0] / 1e3).toFixed(3)} kN`);
}
console.log('t (s)  T (kN)  drop (m)');
console.log(series.slice(0, 40).join('\n'));
