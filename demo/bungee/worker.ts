// The bungee jump's physics, run ahead of the picture. Nothing the viewer does acts on a jump once it
// has started, so the steps can be made in advance: a step costs ~4 ms with the cord slack but up to
// 15 ms while it tightens (new loading histories, new force tables), more than a frame has. On the
// page's own thread that showed as judder just when the cord caught the jumper.
import { loadLearnedMaterials } from '../rope/learned';
import { BungeeSim, lockedCord } from '../rope/bungeeSim';
import { BLOCK, FRAME_HZ, LEAD, stride } from './frames';

export type ToWorker = { type: 'jump'; id: number; kg: number; cords: number; seed: number } | { type: 'played'; id: number; frame: number };
export type FromWorker = { type: 'ready' } | { type: 'failed' } | { type: 'frames'; id: number; first: number; count: number; data: Float32Array };

const post = (m: FromWorker, t: Transferable[] = []) => (self as unknown as Worker).postMessage(m, t);
const mat = loadLearnedMaterials().then((l) => l.find((m) => m.key === 'shockcord_learned'));
mat.then((m) => post({ type: m ? 'ready' : 'failed' }));

let job = 0, played = 0, wake: (() => void) | null = null;
self.onmessage = (ev: MessageEvent<ToWorker>) => {
  const m = ev.data;
  if (m.type === 'played') { if (m.id === job) { played = m.frame; wake?.(); } return; }
  job = m.id; played = 0; wake?.();
  void run(m.id, m.kg, m.cords, m.seed);
};

async function run(id: number, kg: number, cords: number, seed: number) {
  const m = await mat;
  if (!m || id !== job) return;
  const sim = new BungeeSim(lockedCord(m), kg, cords, seed), n = sim.chain.n, S = stride(n);
  const put = (d: Float32Array, o: number) => {
    const c = sim.chain;
    d[o] = sim.t; d[o + 1] = sim.force; d[o + 2] = sim.emax; d[o + 3] = c.brokeAt; d[o + 4] = sim.held ? 1 : 0; d[o + 5] = sim.wet;
    d.set(c.x, o + 6);
    d.set(c.broken, o + 6 + 3 * n);
  };
  let made = 0;
  while (id === job) {
    const data = new Float32Array(S * BLOCK);
    for (let i = 0; i < BLOCK; i++, made++) { if (made) sim.step(1 / FRAME_HZ); put(data, i * S); }
    post({ type: 'frames', id, first: made - BLOCK, count: BLOCK, data }, [data.buffer]);
    if (made - played > LEAD) await new Promise<void>((r) => { wake = r; });
    else await new Promise((r) => setTimeout(r, 0));      // lets a new jump's message in
  }
}
