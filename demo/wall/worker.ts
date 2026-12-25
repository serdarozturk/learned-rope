// A share of the wall's ropes on one processor thread (CpuWall in engines.ts).
import { loadLearnedMaterials } from '../rope/learned';
import type { Chain } from '../rope/chain';
import { WALL, tautRope, wallRope, wallStart } from './setup';

export type ToWall = { type: 'make'; id: number; key: string; kg: number; seeds: number[]; taut: boolean }
  | { type: 'step'; id: number; dt: number; n: number } | { type: 'lift'; id: number } | { type: 'release'; id: number } | { type: 'stop' };
export type FromWall = { type: 'made'; id: number } | { type: 'failed'; id: number }
  | { type: 'done'; id: number; ms: number; x: Float32Array; tension: Float32Array; broken: Uint8Array; peak: Float32Array };

const post = (m: FromWall, t: Transferable[] = []) => (self as unknown as Worker).postMessage(m, t);
const mats = loadLearnedMaterials();
let ropes: Chain[] = [], job = -1;
const N = WALL.nodes, M = N - 1;

self.onmessage = async (ev: MessageEvent<ToWall>) => {
  const m = ev.data;
  if (m.type === 'stop') { job = -1; ropes = []; return; }
  if (m.type === 'make') {
    job = m.id;
    const mat = (await mats).find((q) => q.key === m.key);
    if (job !== m.id) return;
    if (!mat) { post({ type: 'failed', id: m.id }); return; }
    while (mat.warm?.());          // its tables now (0.6 s, once), not in the first catch
    ropes = m.seeds.map((s) => (m.taut ? tautRope : wallRope)(mat, m.kg, s));
    post({ type: 'made', id: m.id });
    return;
  }
  if (m.id !== job) return;
  if (m.type === 'lift') {
    for (const c of ropes) if (c.brokeAt < 0) { c.place(wallStart()); c.pin(M); }
  } else if (m.type === 'release') {
    for (const c of ropes) c.pin(M, false);
  } else {
    const t0 = performance.now();
    for (const c of ropes) for (let i = 0; i < m.n; i++) c.step(m.dt);
    const ms = performance.now() - t0, R = ropes.length;
    const x = new Float32Array(3 * N * R), tension = new Float32Array(M * R), broken = new Uint8Array(M * R), peak = new Float32Array(R);
    ropes.forEach((c, r) => { x.set(c.x, 3 * N * r); tension.set(c.tension, M * r); broken.set(c.broken, M * r); peak[r] = c.peak; });
    post({ type: 'done', id: m.id, ms, x, tension, broken, peak }, [x.buffer, tension.buffer, broken.buffer, peak.buffer]);
  }
};
