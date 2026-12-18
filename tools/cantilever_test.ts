// Bending check of the chain: a horizontal rope clamped at one end (two nodes pinned) sags under
// its own weight. The settled tip deflection against the beam answer with the same moment table:
// curvature kappa(s) from M(kappa) = w (L - s)^2 / 2, tip deflection = int kappa(s) (L - s) ds
// (small slopes). Also the iteration count, since Gauss-Seidel bending converges per iteration.
//   node /tmp/e_cant.mjs [material filter] [segment length m]
import { readFile } from 'node:fs/promises';
import { Chain, G } from '../demo/rope/chain';
import { loadLearnedMaterials } from '../demo/rope/learned';
import { bendMoment } from '../demo/rope/materials';

const mats = await loadLearnedMaterials(async (name) => {
  const b = await readFile(`${process.cwd()}/public/model/${name}`);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
});
const seg = Number(process.argv[3] ?? 0.0325);
const LENGTHS: Record<string, number[]> = {
  steel_learned: [0.3, 0.6, 1.0], nylon_learned: [0.05, 0.1, 0.2], polyester_learned: [0.1, 0.2, 0.4],
};

function beam(mat: { mu: number; diameter: number; bendM?: { kdMax: number; M: number[] } }, L: number) {
  const w = mat.mu * G, t = mat.bendM!, d = mat.diameter, N = 400;
  let tip = 0;
  for (let j = 0; j < N; j++) {
    const s = (j + 0.5) * L / N, M = w * (L - s) ** 2 / 2;
    let lo = 0, hi = 1;   // kappa d
    while (bendMoment(t, hi) < M && hi < 1e4) hi *= 2;
    for (let it = 0; it < 60; it++) { const mid = (lo + hi) / 2; if (bendMoment(t, mid) < M) lo = mid; else hi = mid; }
    tip += (lo / d) * (L - s) * L / N;
  }
  return tip;
}

for (const mat of mats.filter((m) => LENGTHS[m.key] && m.key.includes(process.argv[2] ?? ''))) {
  for (const L of LENGTHS[mat.key]) {
    const nSeg = Math.max(2, Math.round(L / seg)) + 1;   // plus the clamped segment
    const dl = L / (nSeg - 1);
    const row: string[] = [];
    for (const [iters, sweeps] of [[3, 1], [3, 4], [20, 1]]) {
      const pts = Array.from({ length: nSeg + 1 }, (_, i) => [(i - 1) * dl, 1, 0]);
      const c = new Chain(mat, pts, 1);
      c.pin(0); c.pin(1);
      c.iterations = iters; c.bendSweeps = sweeps; c.drag = 8;
      for (let s = 0; s < 360; s++) c.step(1 / 60);
      row.push(`${iters}x${sweeps} ${((1 - c.x[3 * nSeg + 1]) * 1e3).toFixed(2)} mm`);
    }
    console.log(`${mat.key} L ${L} m (${nSeg - 1} segments of ${(dl * 1e3).toFixed(1)} mm): beam ${(beam(mat, L) * 1e3).toFixed(2)} mm; chain ${row.join(', ')}`);
  }
}
