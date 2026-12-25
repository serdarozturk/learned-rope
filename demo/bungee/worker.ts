// The bungee jump's physics, run ahead of the picture. Nothing the viewer does acts on a jump once it
// has started, so the steps can be made in advance: a step costs ~4 ms with the cord slack but up to
// 15 ms while it tightens (new loading histories, new force tables), more than a frame has. On the
// page's own thread that showed as judder just when the cord caught the jumper.
import { loadLearnedMaterials } from '../rope/learned';
import { BungeeSim, lockedCord } from '../rope/bungeeSim';
import { weakest } from '../rope/chain';
import { BLOCK, FRAME_HZ, HEAD, LEAD, stride } from './frames';

export type ToWorker = { type: 'jump'; id: number; rope: string; kg: number; cords: number; seed: number; stick: boolean; rest: boolean } | { type: 'played'; id: number; frame: number };
export type FromWorker = { type: 'ready' } | { type: 'failed' } | { type: 'frames'; id: number; first: number; count: number; data: Float32Array; ms: number; substeps: number };

const post = (m: FromWorker, t: Transferable[] = []) => (self as unknown as Worker).postMessage(m, t);
const mats = loadLearnedMaterials();
const matOf = (rope: string) => mats.then((l) => { const m = l.find((q) => q.key === `${rope}_learned`); return m && rope === 'shockcord' ? lockedCord(m) : m; });
mats.then((l) => post({ type: l.length ? 'ready' : 'failed' }));

let job = 0, played = 0, wake: (() => void) | null = null;
self.onmessage = (ev: MessageEvent<ToWorker>) => {
  const m = ev.data;
  if (m.type === 'played') { if (m.id === job) { played = m.frame; wake?.(); } return; }
  job = m.id; played = 0; wake?.();
  void run(m.id, m.rope, m.kg, m.cords, m.seed, m.stick, m.rest);
};

async function run(id: number, rope: string, kg: number, cords: number, seed: number, stick: boolean, rest: boolean) {
  const m = await matOf(rope);
  if (!m || id !== job) return;
  const sim = new BungeeSim(m, kg, cords, seed, stick), n = sim.chain.n, S = stride(n);
  const last = sim.body.q.slice();
  // near a break the steps are 16 times finer, for the slow motion there
  let fine = false, cut = -1;
  const put = (d: Float32Array, o: number) => {
    const c = sim.chain;
    d[o] = sim.t; d[o + 1] = sim.shown; d[o + 2] = sim.emax; d[o + 3] = c.brokeAt; d[o + 4] = sim.held ? 1 : 0; d[o + 5] = sim.wet;
    [d[o + 6], d[o + 7]] = weakest(c);
    d[o + 8] = sim.peak;
    if (c.brokeAt >= 0 && cut < 0) cut = sim.t;
    fine = c.brokeAt < 0 ? d[o + 7] > 0.85 : sim.t < cut + 0.13;
    d.set(c.x, o + HEAD);
    d.set(c.broken, o + HEAD + 3 * n);
    const b = o + HEAD + 3 * n + n - 1, { x, q } = sim.body;
    d[b] = x[0]; d[b + 1] = x[1]; d[b + 2] = x[2];
    sim.body.com(d, b + 3);
    // the same sign as in the frame before, so that the player can blend them
    for (let k = 0; k < last.length; k += 4) {
      const s = q[k] * last[k] + q[k + 1] * last[k + 1] + q[k + 2] * last[k + 2] + q[k + 3] * last[k + 3] < 0 ? -1 : 1;
      for (let a = 0; a < 4; a++) d[b + 6 + k + a] = last[k + a] = s * q[k + a];
    }
  };
  // `rest`: the jumper hanging still after the jump. The jump runs unseen; once the cord has turned the
  // fall round, the bounces are braked (they would take a minute to die out), and what is shown starts
  // when the body has come to rest, without the brake.
  for (let i = 1, still = 0; rest && still < 20 && i < 60 * FRAME_HZ && sim.chain.brokeAt < 0; i++) {
    sim.step(1 / FRAME_HZ);
    if (sim.turned) still = sim.calm(1 / FRAME_HZ) < 0.06 ? still + 1 : 0;
    if (i % 30 === 0) { await new Promise((r) => setTimeout(r, 0)); if (id !== job) return; }
  }
  let made = 0;
  while (id === job) {
    const data = new Float32Array(S * BLOCK), t0 = performance.now();
    for (let i = 0; i < BLOCK; i++, made++) { if (made) sim.step(1 / FRAME_HZ / (fine ? 16 : 1)); put(data, i * S); }
    post({ type: 'frames', id, first: made - BLOCK, count: BLOCK, data, ms: performance.now() - t0, substeps: sim.work }, [data.buffer]);
    // ahead of the picture: some time to prepare the other ropes' tables (0.7 s in all for steel, which its first jump would lack)
    if (made - played > LEAD / 5) for (const l = await mats, until = performance.now() + 12; performance.now() < until && l.some((q) => q.warm?.()););
    if (made - played > LEAD) await new Promise<void>((r) => { wake = r; });
    else await new Promise((r) => setTimeout(r, 0));      // lets a new jump's message in
  }
}
