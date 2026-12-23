// Repeated drops on the rope law alone (headless, no chain): one uniform segment takes the drop
// energy m g (h + stretch) quasi-statically, then unloads to slack, again and again. Shows whether
// the loss per drop comes from the law or from the chain around it. Per drop: peak, share of the
// loading work given back, peak strain and the strain where the force ends.
//   node redrop_law.mjs [material] [kg] [rope m] [fall m] [drops] [slack strain or 'set'] [raw | dyn]
// 'dyn': the weight moves in time (one massless segment), with the extra force of a first fast
// loading (src/material/timeEffects.ts); 'back' is then the speed regained, squared, over the fall's.
// 'slack strain' is the strain at the last reversal the reload is given (what a slack rope reports).
import { readFile } from 'node:fs/promises';
import { loadLearnedMaterials } from '../demo/rope/learned';
import { MATERIALS } from '../demo/rope/materials';
import { relaxForce } from '../src/material/timeEffects';

const [key = 'nylon_learned', kgS = '43.6', LS = '0.8', hS = '0.8', nS = '9', slack = 'set', mode = ''] = process.argv.slice(2);
const mats = [...MATERIALS, ...await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
})];
const mat = mats.find((m) => m.key === key)!;
const kg = Number(kgS), L = Number(LS), h = Number(hS), de = 1e-4;
const law = mat.segmentLaw?.();
let em = 0, er = 0, dir = 1;
const at = (e: number) => {
  if (law) { em = Math.max(em, e); return mode === 'raw' ? mat.branch!(e, em, er, dir) : law.force(e, em, er, dir); }
  if (e >= em) { em = e; return mat.tension(e); }      // classic: straight line from the set
  const es = mat.setStrain(em);
  return e <= es ? 0 : mat.tension(em) * (e - es) / (em - es);
};
const out: string[] = [];
let e0 = 0;
if (mode === 'dyn') {
  const te = mat.time, dt = 2e-5;
  let relax = 0, lawMax = 0;
  for (let d = 0; d < Number(nS); d++) {
    if (d > 0) { dir = 1; er = e0; }
    let e = e0, v = Math.sqrt(2 * 9.81 * (h + e0 * L)), peak = 0, top = 0, t = 0, tp = 0;
    const v0 = v;
    relax = 0;
    for (;;) {
      if (v < 0 && dir > 0) { dir = -1; er = e; top = e; }
      const Fl = Math.max(at(e), 0);
      if (Fl > lawMax) { if (te) relax += te.relaxGain * (Fl - lawMax); lawMax = Fl; }
      if (te) relax /= 1 + dt / te.relaxTau;
      const F = Fl > 0 && te ? Fl + relaxForce(te, relax, lawMax, Fl) : Fl;
      if (F > peak) { peak = F; tp = t; }
      if (v < 0 && F <= 0) break;
      v += (9.81 - F / kg) * dt; e += v * dt / L; t += dt;
    }
    e0 = Math.max(e, 0);
    out.push(`#${d + 1} ${(peak / 1e3).toFixed(2)} kN @${(1e3 * tp).toFixed(0)} ms back ${(100 * v * v / v0 ** 2).toFixed(0)} % e ${(100 * top).toFixed(1)} end ${(100 * e0).toFixed(1)}`);
  }
  console.log(`${key} dyn${te ? '' : ' (no time effects)'}: ${out.join(' | ')}`);
  process.exit(0);
}
for (let d = 0; d < Number(nS); d++) {
  if (d > 0) { dir = 1; er = slack === 'set' ? e0 : Number(slack); }
  let W = 0, e = e0, f = at(e), peak = 0;
  while (e < 0.6) {                                    // load until the fall energy is taken up
    const g = at(e + de); W += 0.5 * (f + g) * de * L; e += de; f = g; peak = Math.max(peak, f);
    if (W >= kg * 9.81 * (h + e * L)) break;
  }
  const top = e; dir = -1; er = top;
  let U = 0, end = 0;
  while (e > 0) { const g = at(e - de); U += 0.5 * (f + g) * de * L; e -= de; f = g; if (g <= 0) { end = e; break; } }
  e0 = Math.max(end, 0);
  out.push(`#${d + 1} ${(peak / 1e3).toFixed(2)} kN back ${(100 * U / W).toFixed(0)} % e ${(100 * top).toFixed(1)} end ${(100 * end).toFixed(1)}`);
}
console.log(`${key} slack ${slack} ${mode}: ${out.join(' | ')}`);
