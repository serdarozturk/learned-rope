// Mouse-hand test on the chain preview solver (headless): the preview's scenarios (2 m rope;
// hang: from 3.2 m with a block at the end; span: between two posts with the block in the
// middle; bar: 2.6 m over a bar to a high anchor, block on the free end; free: on the ground),
// then the hand grabs a node and moves it as a mouse would.
// Reports the largest tension / local strength, whether the rope broke, and the hand force.
//
//   npx esbuild tools/hand_test.ts --bundle --platform=node --format=esm --outfile=/tmp/hand.mjs \
//     --define:import.meta.env.BASE_URL='"/"' && node /tmp/hand.mjs [kg] [material filter]
import { readFile } from 'node:fs/promises';
import { Chain } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';
import type { RopeMaterial } from '../demo/rope/materials';

const learned = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});

const N = 81, dt = 1 / 60;
const KG = Number(process.argv[2] ?? 225), only = process.argv[3] ?? '';
const BAR = { x: 0, y: 2.4, r: Number(process.env.BAR_D ?? 0.06) / 2, z0: -0.6, z1: 0.6, mu: 0.25 }, ANCHOR = [-0.8, 2.0];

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

// the preview's set-up of each scenario: chain and the weight node
function build(mat: RopeMaterial, scn: string): [Chain, number] {
  const len = scn === 'bar' ? 2.6 : 2, dl = len / (N - 1), rr = mat.diameter / 2;
  const overBar = polyline([[ANCHOR[0] + 0.045, ANCHOR[1]], [BAR.x - 0.01, BAR.y + BAR.r + rr],
    [BAR.x + 0.02, BAR.y + BAR.r + rr], [BAR.x + BAR.r + rr + 0.003, BAR.y], [BAR.x + BAR.r + rr + 0.003, -10]]);
  const pts = Array.from({ length: N }, (_, i) => {
    const t = i * dl, u = i / (N - 1);
    if (scn === 'bar') return overBar(t);
    if (scn === 'hang') return [0, 3.2 - t, 0];
    if (scn === 'span') return [-0.9 + 1.8 * u, 1.6 - Math.sqrt(1 - 0.81) * (1 - Math.abs(2 * u - 1)), 0];
    return [-1 + t, rr + 0.002, 0];
  });
  const c = new Chain(mat, pts, 3);
  if (scn === 'hang') c.pin(0);
  if (scn === 'span') { c.pin(0); c.pin(N - 1); }
  if (scn === 'bar') { c.bars.push(BAR); c.pin(0); }
  return [c, scn === 'hang' ? N - 1 : scn === 'span' ? 40 : scn === 'bar' ? N - 1 : -1];
}

// a move: scenario, node, and the mouse target as an offset from the grab point over time
// (s after the grab); a null offset releases the rope
type Move = [string, string, number, (t: number) => number[] | null];
const MOVES: Move[] = [
  ['hang', 'grab with a 5 cm jump down', 20, () => [0, -0.05, 0]],
  ['hang', 'drag sideways 0.5 m at 2 m/s', 40, (t) => [Math.min(t * 2, 0.5), 0, 0]],
  ['hang', 'pull down 0.3 m, let go', 20, (t) => (t < 0.6 ? [0, -Math.min(t, 0.3), 0] : null)],
  ['hang', 'lift 0.3 m, let go', 60, (t) => (t < 0.6 ? [0, Math.min(t, 0.3), 0] : null)],
  ['hang', 'flick 1 m at 8 m/s, let go', 50, (t) => (t < 0.3 ? [Math.min(8 * t, 1), 0, 0] : null)],
  ['span', 'pull the middle down 0.3 m', 30, (t) => [0, -Math.min(t, 0.3), 0]],
  ['span', 'flick sideways 1 m, let go', 30, (t) => (t < 0.3 ? [0, 0, Math.min(8 * t, 1)] : null)],
  ['bar', 'pull the anchor side down', 15, (t) => [0, -Math.min(t, 0.4), 0]],
  ['bar', 'lift the weight side 0.3 m, let go', 70, (t) => (t < 0.6 ? [0, Math.min(t, 0.3), 0] : null)],
  ['free', 'fling an end up 1 m, let go', 0, (t) => (t < 0.25 ? [0, Math.min(8 * t, 1), 0] : null)],
];

for (const mat of learned.filter((m) => m.key.includes(only))) {
  for (const [scn, name, node, path] of MOVES) {
    const [chain, wn] = build(mat, scn);
    // weight ramps in over ~1 s as in the preview, then settles
    for (let s = 0; s < 180; s++) {
      if (wn >= 0) chain.hang(wn, KG * Math.min(1, s / 60));
      chain.step(dt);
      if (process.argv[4] === 'setup' && name === MOVES[0][1] && s % 3 === 0) {
        console.log(`${(s * dt).toFixed(3)} y ${chain.x[3 * wn + 1].toFixed(5)} vy ${chain.v[3 * wn + 1].toFixed(3)} ` +
          `T0 ${(chain.tension[0] / 1e3).toFixed(2)} Tend ${(chain.tension[N - 2] / 1e3).toFixed(2)} kN  seg 0: ` +
          `max ${chain.epsMax[0].toFixed(4)} rev ${chain.epsRev[0].toFixed(4)} dir ${chain.dir[0]} set ${chain.epsSet[0].toFixed(4)}`);
      }
    }
    const base = Math.max(...chain.tension);
    chain.grab(node);
    const g0 = [chain.x[3 * node], chain.x[3 * node + 1], chain.x[3 * node + 2]];
    let ratio = 0, peak = 0, hand = 0;
    const trace = process.argv[4] === name;
    for (let s = 0; s < 150; s++) {
      if (trace && wn >= 0) {
        const kmax = chain.tension.indexOf(Math.max(...chain.tension));
        console.log(`${(s * dt).toFixed(3)} y ${chain.x[3 * wn + 1].toFixed(4)} vy ${chain.v[3 * wn + 1].toFixed(2)} ` +
          `Tmax ${(Math.max(...chain.tension) / 1e3).toFixed(2)} kN @${kmax} len ${chain.ropeLength().toFixed(4)} held ${chain.held}`);
      }
      const o = path(s * dt);
      if (o === null) { if (chain.held >= 0) chain.release(); }
      else chain.heldTarget = [g0[0] + o[0], Math.max(g0[1] + o[1], chain.radius), g0[2] + o[2]];
      chain.step(dt);
      for (let k = 0; k < N - 1; k++) {
        if (chain.broken[k]) continue;
        ratio = Math.max(ratio, chain.tension[k] / chain.strength[k]);
        peak = Math.max(peak, chain.tension[k]);
      }
      hand = Math.max(hand, chain.handForce());
    }
    ratio = Math.max(ratio, chain.peak / Math.min(...chain.strength));
    const broke = chain.brokeAt >= 0 ? `BROKE at seg ${chain.brokeAt}` : 'ok';
    console.log(`${mat.key.slice(0, 9).padEnd(9)} ${scn.padEnd(4)} ${name.padEnd(36)} rest ${(base / 1e3).toFixed(2)}  ` +
      `peak ${(chain.peak / 1e3).toFixed(2)} kN  T/strength ${ratio.toFixed(2)}  hand ${(hand / 1e3).toFixed(2)} kN  ${broke}`);
  }
}
