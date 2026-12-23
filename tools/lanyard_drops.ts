// Measured drops of spliced lanyards (NBSIR 76-1146, Table A-12; docs/literature.md) against the
// demo's nylon and polyester. No knots in these lanyards. A rigid weight falls 6 ft on a lanyard of
// 6, 8 or 10 ft. The products differ from ours, so everything is compared as a share of the break
// load, with the weight scaled in two ways:
//   load    by the ratio of the break loads (same weight / break load, same fall / length)
//   energy  also by the ratio of the stretch at break, so that the fall asks for the same share
//           of what the rope can take up: leaves the shape of the curve, the rate and the loss
// First the method alone: NBS's own calculation from slow pulls of the same lanyards.
//   node lanyard_drops.mjs [rope key ...]     env LD_HZ (default 240)
import { readFile } from 'node:fs/promises';
import { Chain } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';
import { MATERIALS } from '../demo/rope/materials';
import { dropShape } from '../demo/rope/dropShape';

const LBF = 4.44822, LB = 0.453592, FT = 0.3048;
// break load lbf and stretch at break (read off Fig. A-11, about +-0.01) of the lanyards pulled;
// rows: length ft, weight lb, measured peak lbf (NaN: off the scale), NBS from slow pulls 1 and 2,
// measured width of the pulse at half height s
const SETS = [
  { name: '1/2 in nylon', like: 'nylon', mbl: 5840, eb: 0.46, rows: [
    [6, 250, 2597, 3319, 2729, 0.12], [6, 350, 3896, 4560, 3726, 0.11], [8, 250, 2277, 2754, 2287, 0.14],
    [8, 350, 3130, 3823, 3152, 0.15], [10, 250, 1910, 2371, 1999, 0.18], [10, 350, 3143, 3322, 2786, 0.16]] },
  { name: '5/8 in nylon', like: 'nylon', mbl: 8710, eb: 0.47, rows: [
    [6, 250, 2565, 3314, 3363, 0.13], [6, 350, 3410, 4429, 4341, 0.13], [8, 250, 2465, 2737, 2826, 0.14],
    [8, 350, 3145, 3692, 3698, 0.15], [10, 250, 2330, 2359, 2474, 0.16], [10, 350, 2930, 3212, 3257, 0.17]] },
  { name: '1/2 in polyester', like: 'polyester', mbl: 5583, eb: 0.31, rows: [
    [6, 250, NaN, 4302, 4286, 0.07], [8, 250, 3762, 3610, 3617, 0.08],
    [10, 250, 3483, 3154, 3176, 0.10], [10, 350, 4582, 4147, 4163, 0.10]] },
];
const EB: Record<string, number> = { nylon: 0.30, polyester: 0.12 };   // ours, slow pull

const mats = [...MATERIALS, ...await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
})];
const keys = process.argv.slice(2), N = 41, dt = 1 / Number(process.env.LD_HZ ?? 240);
const mean = (q: number[]) => { const g = q.filter(Number.isFinite); return g.reduce((a, b) => a + b, 0) / g.length; };

function drop(key: string, kg: number, L: number, fall: number) {
  const c = new Chain(mats.find((m) => m.key === key)!, dropShape(0, 4.5, L, fall, N), 7);
  for (let k = 0; k < N - 1; k++) c.strength[k] = Infinity;
  c.pin(0); c.hang(N - 1, kg); c.pin(N - 1);
  const F: number[] = [];
  for (let s = 0; s * dt < 0.3 + 1.3; s++) {
    if (s * dt >= 0.3 && c.pinned[N - 1]) c.pin(N - 1, false);
    c.step(dt);
    if (s * dt >= 0.3) F.push(c.tension[0]);
  }
  const q = Math.max(...F), k = F.indexOf(q);
  let a = k, b = k;
  while (a > 0 && F[a] > q / 2) a--;
  while (b < F.length - 1 && F[b] > q / 2) b++;
  return { peak: q, half: (b - a) * dt };
}

for (const set of SETS) {
  if (!keys.length) {
    const r = set.rows.flatMap((q) => [q[3] / q[2], q[4] / q[2]]);
    console.log(`${set.name.padEnd(17)} NBS from slow pulls / measured: mean ${mean(r).toFixed(2)}`);
    continue;
  }
  for (const key of keys.filter((k) => k.startsWith(set.like))) {
    const mbl = mats.find((m) => m.key === key)!.mbl;
    for (const [how, f] of [['load', 1], ['energy', EB[set.like] / set.eb]] as [string, number][]) {
      const out: string[] = [], rp: number[] = [], rw: number[] = [];
      for (const [ft, lb, meas, , , width] of set.rows) {
        const d = drop(key, lb * LB * mbl / (set.mbl * LBF) * f, ft * FT, 6 * FT);
        const m = meas / set.mbl, o = d.peak / mbl;
        rp.push(o / m); rw.push(d.half / width);
        out.push(`${ft}ft/${lb} ${(100 * m).toFixed(0)}|${(100 * o).toFixed(0)} ${(1e3 * d.half).toFixed(0)}ms`);
      }
      console.log(`${set.name.padEnd(17)} ${key.padEnd(18)} ${how.padEnd(6)} peak x${mean(rp).toFixed(2)} width x${mean(rw).toFixed(2)} | % of break load, measured|ours: ${out.join(', ')}`);
    }
  }
}
