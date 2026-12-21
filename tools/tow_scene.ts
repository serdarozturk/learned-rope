// The demo's towing scene on the CPU chain: a rope lies slack on the ground between a vehicle's
// hitch (0.5 m up) and a steel block (a sled, ground friction 0.6). The vehicle pulls away at a
// set speed; the rope snaps taut and has to bring the block up to that speed. Prints the peak
// tension, the energy check sqrt(k m) v (linear rope, rigid vehicle) and whether it held.
//   node /tmp/tow_scene.mjs [kg] [speed m/s] [rope length m] [slack m]
//   env: TS_ROPES (keys, comma separated), TS_HZ (frame rate; the demo steps at 60), TS_T (s),
//   TS_SEED (random strengths), TS_LOG (a line every 0.25 s)
import { readFile } from 'node:fs/promises';
import { Chain, G, weightSide } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';
import { MATERIALS } from '../demo/rope/materials';
import { towShape } from '../demo/rope/towShape';

const mats = [...MATERIALS, ...await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
})];
const kg = Number(process.argv[2] ?? 500), V = Number(process.argv[3] ?? 2), L = Number(process.argv[4] ?? 4);
const SLACK = Number(process.argv[5] ?? 0.5);
const N = 81, dt = 1 / Number(process.env.TS_HZ ?? 60), ACC = 3, T = Number(process.env.TS_T ?? 6), T0 = 0.5;
const SEED = Number(process.env.TS_SEED ?? 3);   // the segments' random strengths
const ROPES = (process.env.TS_ROPES ?? 'nylon_learned,polyester_learned,steel_learned,shockcord_learned').split(',');

function run(key: string, breakable: boolean) {
  const mat = mats.find((m) => m.key === key)!;
  const c = new Chain(mat, towShape(0, L, SLACK, kg, mat.diameter / 2, N), SEED);
  c.hang(N - 1, kg);
  // the hitch: the hand mechanism made rigid (a vehicle does not give)
  c.handStiffness = 1e8; c.handMaxForce = 1e9;
  c.grab(0);
  if (!breakable) for (let k = 0; k < N - 1; k++) c.strength[k] = Infinity;
  let peak = 0, tPeak = 0, vBox = 0, xv = 0, vv = 0;
  const x0 = c.x[3 * (N - 1)];
  const log: string[] = [];
  for (let s = 0; s * dt < T; s++) {
    const t = s * dt;
    if (t >= T0) { vv = Math.min(V, vv + ACC * dt); xv += vv * dt; }
    c.heldTarget = [xv, c.heldTarget[1], 0];
    c.step(dt);
    const F = c.handForce();
    if (F > peak) { peak = F; tPeak = t; }
    vBox = c.v[3 * (N - 1)];
    if (s % Math.round(0.25 / dt) === 0) log.push(`t ${t.toFixed(2)} vehicle ${xv.toFixed(2)} m ${vv.toFixed(1)} m/s · hitch ${(F / 1e3).toFixed(2)} kN · block ${(c.x[3 * (N - 1)] - x0).toFixed(2)} m ${vBox.toFixed(2)} m/s`);
  }
  return { peak: Math.max(peak, c.peak), tPeak, broke: c.brokeAt, mbl: mat.mbl, moved: c.x[3 * (N - 1)] - x0, vBox, log };
}

console.log(`== block ${kg} kg (sled, mu 0.6: ${(0.6 * kg * G / 1e3).toFixed(2)} kN to drag), vehicle ${V} m/s, rope ${L} m with ${SLACK} m slack, ${1 / dt} Hz`);
for (const key of ROPES) {
  const a = run(key, false), b = run(key, true);
  console.log(`${key.padEnd(18)} peak ${(a.peak / 1e3).toFixed(2)} kN @${a.tPeak.toFixed(2)} s (MBL ${(a.mbl / 1e3).toFixed(2)}), block moved ${a.moved.toFixed(2)} m at ${a.vBox.toFixed(2)} m/s; ` +
    `with strengths: ${b.broke >= 0 ? `broke (seg ${b.broke}, peak ${(b.peak / 1e3).toFixed(2)})` : 'held'}`);
  if (process.env.TS_LOG) console.log('  ' + a.log.join('\n  '));
}
