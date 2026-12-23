// An overhand knot pulled tight on the CPU chain, without gravity: does the rope hold itself
// (Chain.selfContacts)? A 1 m rope, both ends pulled by weights' worth of force through hands that
// move apart. Without the contact the knot falls out (the rope ends straight, its end-to-end length
// back to the rope's); with it a knot stays: rope is left over in it.
//   node bundle.mjs [material filter] [nodes] [frames]
import { readFile } from 'node:fs/promises';
import { Chain, closest } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';

const mats = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
const TR = Number(process.env.KT ?? 2.8);   // half range of the start curve: longer tails with more
const only = process.argv[2] ?? 'nylon', N = Number(process.argv[3] ?? 121), FR = Number(process.argv[4] ?? 300);
for (const mat of mats.filter((q) => q.key.includes(only))) for (const on of [false, true]) {
  // open trefoil (overhand) curve, scaled to 1 m of rope and resampled
  const raw: number[][] = [], R = 0.05;
  for (let i = 0; i <= 2000; i++) {
    const t = -TR + 2 * TR * i / 2000;   // polynomial trefoil: (t^3 - 3t, t^4 - 4t^2, t^5/5 - 2t)
    raw.push([R * (t ** 3 - 3 * t), R * 0.7 * (t ** 4 - 4 * t * t), R * 0.8 * (t ** 5 / 5 - 2 * t)]);
  }
  const s = [0];
  for (let i = 1; i < raw.length; i++) s.push(s[i - 1] + Math.hypot(...raw[i].map((v, d) => v - raw[i - 1][d])));
  const len = s[s.length - 1], k = 1 / len;
  const pts = Array.from({ length: N }, (_, i) => {
    const u = i * len / (N - 1);
    let j = 1; while (j < raw.length - 1 && s[j] < u) j++;
    const f = (u - s[j - 1]) / (s[j] - s[j - 1]);
    return raw[j].map((v, d) => k * (raw[j - 1][d] + (v - raw[j - 1][d]) * f) + (d === 1 ? 5 : 0));
  });
  const c = new Chain(mat, pts, 3);
  if (!on) c.selfGap = 0;
  c.drag = 3;
  c.pin(0); c.pin(N - 1);
  const e0 = pts[0], e1 = pts[N - 1], u = e1.map((v, d) => v - e0[d]), D0 = Math.hypot(...u);
  const near = [0, 0, 0, 0, 0], G = 9.81;
  let dMin = Infinity, out = '';
  { let d0 = Infinity; for (let i = 0; i < N - 1; i++) for (let j = i + 3; j < N - 1; j++) { closest(c.x, 3 * i, 3 * j, near); d0 = Math.min(d0, Math.hypot(near[2], near[3], near[4])); } out += `\n   start nearest ${(d0 / mat.diameter).toFixed(2)} d`; }
  for (let f = 0; f < FR; f++) {
    // the ends move apart at 0.25 m/s until the rope carries 500 N
    const go = Math.max(c.tension[0], c.tension[N - 2]) < 500 && c.brokeAt < 0;
    if (go) for (const [i, sg] of [[0, -1], [N - 1, 1]]) for (let d = 0; d < 3; d++) c.x[3 * i + d] += sg * 0.125 / 60 * u[d] / D0;
    for (let i = 0; i < N; i++) c.v[3 * i + 1] += G / 60;   // (no gravity)
    c.step(1 / 60);
    const skip = on ? c.selfSkip() : 3;
    let dn = Infinity;
    for (let i = 0; i < N - 1; i++) for (let j = i + skip; j < N - 1; j++) { closest(c.x, 3 * i, 3 * j, near); dn = Math.min(dn, Math.hypot(near[2], near[3], near[4])); }
    dMin = Math.min(dMin, dn);
    if (f % Math.round(FR / 6) === 0 || f === FR - 1) {
      const e = Math.hypot(c.x[3 * N - 3] - c.x[0], c.x[3 * N - 2] - c.x[1], c.x[3 * N - 1] - c.x[2]);
      out += `\n   t ${(f / 60).toFixed(1)} ends ${(e * 1e3).toFixed(0)} mm, rope ${(1e3 * c.ropeLength()).toFixed(0)} mm, in the knot ${(1e3 * (c.ropeLength() - e)).toFixed(0)} mm, T ${c.tension[0].toFixed(0)} / mid ${c.tension[(N >> 1) - 1].toFixed(0)} N, nearest ${(dn / mat.diameter).toFixed(2)} d`;
    }
  }
  console.log(`${mat.key} d ${(mat.diameter * 1e3).toFixed(1)} mm, segment ${(1e3 / (N - 1)).toFixed(1)} mm, contact ${on ? 'on' : 'off'}: nearest ${(dMin / mat.diameter).toFixed(2)} d, peak ${c.peak.toFixed(0)} N${c.brokeAt >= 0 ? ' BROKE at ' + c.brokeAt : ''}${out}`);
}
