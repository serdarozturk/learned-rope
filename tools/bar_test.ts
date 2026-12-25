// Break over a bar on the chain preview solver (headless): a U round a bar of diameter D
// (180 deg wrap, as the fibre-level bend sweep: one leg pinned, a block on the other whose
// weight rises slowly until the rope breaks; no friction on the bar, so both legs carry the same
// tension, as with the reference's two clamps), and the same rope hanging straight with the same
// strengths. Prints the break load of each, where it broke and the smallest strength factor on
// the bar; the ratio of the break loads is the bend efficiency the chain shows.
// The chain resolves a bar only when its diameter is about twice the segment length or more
// (node contacts): use enough nodes (n) for thin bars.
//
//   npx esbuild tools/bar_test.ts --bundle --platform=node --format=esm --outfile=/tmp/bar.mjs \
//     --define:import.meta.env.BASE_URL='"/"' && node /tmp/bar.mjs [material filter] [D/d list] [seeds] [n]
import { readFile } from 'node:fs/promises';
import { Chain, G } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';
import { bendEfficiency, type RopeMaterial } from '../demo/rope/materials';

const learned = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
const only = process.argv[2] ?? 'learned';
const DDS = (process.argv[3] ?? '4,8').split(',').map(Number);
const SEEDS = Number(process.argv[4] ?? 1);
const N = Number(process.argv[5] ?? 161), dt = 1 / 60, RAMP = 12;   // s to 1.3 x MBL
const WRAP = Number(process.env.BAR_WRAP ?? 180) * Math.PI / 180;   // wrap angle, degrees
const SEED0 = Number(process.env.BAR_SEED ?? 1);
const MU = Number(process.env.BAR_MU ?? 0);
const STRAIGHT = !process.env.BAR_ONLY;                              // BAR_ONLY=1: without the straight pulls

function polyline(P: number[][]) {
  return (t: number) => {
    for (let j = 0; j + 1 < P.length; j++) {
      const L = Math.hypot(P[j + 1][0] - P[j][0], P[j + 1][1] - P[j][1]);
      if (t <= L || j + 2 === P.length) {
        const u = t / L;
        return [P[j][0] + (P[j + 1][0] - P[j][0]) * u, P[j][1] + (P[j + 1][1] - P[j][1]) * u, 0];
      }
      t -= L;
    }
    return [0, 0, 0];
  };
}

// a weight on node wn rising from 1.5 % of the break load (a slack U slid over the bar first)
// until the rope breaks; returns [break tension, segment, smallest strength factor seen]
function pull(c: Chain, wn: number, mat: RopeMaterial) {
  const top = 1.3 * mat.mbl / G;
  let bfMin = 1;
  const prev = new Float64Array(c.n - 1).fill(1);   // factors of the last frame before the break
  for (let s = 0; s < RAMP * 60 + 120; s++) {
    c.hang(wn, top * (0.015 + 0.985 * Math.min(1, s * dt / RAMP)));
    c.step(dt);
    if (process.env.BAR_TRACE && s < Number(process.env.BAR_TRACE) && c.wrapSide) {
      let T = 0, kT = 0, nw = 0, wa = 0;
      for (let k = 0; k < c.n - 1; k++) {
        if (c.tension[k] > T) { T = c.tension[k]; kT = k; }
        if (c.wrapSide[k] !== 0) { nw++; wa = Math.max(wa, c.wrapAng[k]); }
      }
      const o = 3 * wn;
      console.log(`   ${(s * dt).toFixed(3)} s  T ${(T / 1e3).toFixed(2)} kN @${kT}  wrapped ${nw} (max arc ${(wa * 180 / Math.PI).toFixed(0)} deg)  ` +
        `weight y ${c.x[o + 1].toFixed(3)}  nodes ${kT}: ${c.x[3 * kT].toFixed(3)},${c.x[3 * kT + 1].toFixed(3)}  ${c.x[3 * kT + 3].toFixed(3)},${c.x[3 * kT + 4].toFixed(3)}`);
    }
    if (c.brokeAt >= 0) {
      if (process.env.BAR_DEBUG) {
        const k = c.brokeAt;
        console.log(`   break seg ${k}: strength ${(c.strength[k] / 1e3).toFixed(2)} kN x factor ${prev[k].toFixed(2)} = ` +
          `${(c.strength[k] * prev[k] / 1e3).toFixed(2)} kN; factors ${k - 3}..${k + 3}: ${Array.from(prev.slice(k - 3, k + 4), (v) => v.toFixed(2)).join(' ')}; ` +
          `run strengths ${Array.from(c.strength.slice(k - 3, k + 4), (v) => (v / 1e3).toFixed(1)).join(' ')}`);
      }
      return [c.peakBeforeBreak, c.brokeAt, bfMin, prev[c.brokeAt]];
    }
    prev.set(c.bendFactor);
    for (let k = 0; k < c.n - 1; k++) bfMin = Math.min(bfMin, c.bendFactor[k]);
  }
  let T = 0;
  for (let k = 0; k < c.n - 1; k++) T = Math.max(T, c.tension[k]);
  console.log(`   no break: largest tension ${(T / 1e3).toFixed(2)} kN, weight ${(top * G / 1e3).toFixed(2)} kN`);
  return [NaN, -1, bfMin, 1];
}

for (const mat of learned.filter((m) => m.key.includes(only))) {
  const rr = mat.diameter / 2;
  for (const Dd of DDS) {
    const effs: number[] = [], toMbl: number[] = [];
    let line = '';
    for (let seed = SEED0; seed < SEED0 + SEEDS; seed++) {
      const bar = { x: 0, y: 2.6, r: Dd * rr, z0: -0.6, z1: 0.6, mu: MU };
      // 1 m of leg up to the bar, half a turn over it (or WRAP), right leg down 1 m
      const R = bar.r + rr + 0.001, s = Math.sin(WRAP), q = Math.cos(WRAP);
      const P: number[][] = [[R * q - s, bar.y + R * s + q], [R * q, bar.y + R * s]];
      for (let a = 1; a <= 48; a++) { const th = WRAP * (1 - a / 48); P.push([R * Math.cos(th), bar.y + R * Math.sin(th)]); }
      P.push([R, bar.y - 1]);
      const len = 2 + WRAP * R, f = polyline(P);
      const bc = new Chain(mat, Array.from({ length: N }, (_, i) => f(i * len / (N - 1))), seed);
      bc.addBar(bar); bc.pin(0);
      const [Tb, kb, bf, bfk] = pull(bc, N - 1, mat);
      const hc = new Chain(mat, Array.from({ length: N }, (_, i) => [0, 3.2 - i * len / (N - 1), 0]), seed);
      hc.pin(0);
      const [Th, kh] = STRAIGHT ? pull(hc, N - 1, mat) : [NaN, -1];
      effs.push(Tb / Th); toMbl.push(Tb / mat.mbl);
      line += `\n   seed ${seed}: bar ${(Tb / 1e3).toFixed(2)} kN at seg ${kb} (${bfk < 1 ? `on the bar, factor ${bfk.toFixed(2)}` : 'off the bar'}; ` +
        `smallest factor on the bar ${bf.toFixed(2)}), straight ${(Th / 1e3).toFixed(2)} kN at seg ${kh}`;
    }
    const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
    const tab = mat.bendEff ? bendEfficiency(mat.bendEff, Dd, WRAP).toFixed(2) : '-';
    // the straight rope's expected break is the MBL (Chain draws its strengths so), so bar / MBL
    // is the efficiency without the scatter of one straight pull
    console.log(`${mat.key} D/d ${Dd} (bar ${(2000 * Dd * rr).toFixed(0)} mm, segment ${(1000 * 2 / (N - 1)).toFixed(1)} mm): ` +
      `bar / MBL ${mean(toMbl).toFixed(2)}, bar / straight ${mean(effs).toFixed(2)}, table ${tab}` + line);
  }
}
