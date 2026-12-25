// The wall's ropes on the processor or on the graphics card: the same ropes (setup.ts), the same steps,
// behind one interface. The processor's share is spread over its threads; the graphics card takes all
// ropes in one go, as copies of one chain that differ in their strengths.
import { ChainGPU } from '../../src/gpu/chainGPU';
import type { Chain } from '../rope/chain';
import { ROPE, type GpuContext } from '../rope/gpuChain';
import type { RopeMaterial } from '../rope/materials';
import { WAKE } from '../rope/trial';
import { WALL, WALL_DT, tautRope, wallRope } from './setup';
import type { FromWall, ToWall } from './worker';

const N = WALL.nodes, M = N - 1;
export type Where = 'CPU' | 'GPU';
export interface WallState { x: Float32Array; tension: Float32Array; broken: Uint8Array; peak: Float32Array }
export interface WallEngine {
  readonly where: Where;
  ready: boolean; failed: boolean;
  busy: number;                                 // calls of step asked for and not back yet
  state: WallState | null;                      // of the last step that is back
  done: ((ms: number) => void) | null;          // called for each step that is back, with the time its ropes took
  step(dt: number, n: number): void;            // n steps of dt
  lift(): void;                                 // the weights of the whole ropes back up, held (only while busy = 0)
  release(): void;
  destroy(): void;
}

/** Threads the ropes may use: two are left for the page and the picture. */
export const threads = () => Math.max(1, (navigator.hardwareConcurrency || 4) - 2);

// the workers live as long as the page: each loads the model once
const crew: { worker: Worker; hear: ((m: FromWall) => void) | null }[] = [];
let jobs = 0;
function hire(n: number) {
  while (crew.length < n) {
    const c: (typeof crew)[number] = { worker: new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' }), hear: null };
    c.worker.onmessage = (ev: MessageEvent<FromWall>) => c.hear?.(ev.data);
    c.worker.onerror = () => c.hear?.({ type: 'failed', id: -1 });
    crew.push(c);
  }
  return crew.slice(0, n);
}

export class CpuWall implements WallEngine {
  readonly where = 'CPU';
  ready = false; failed = false; busy = 0;
  state: WallState;
  done: ((ms: number) => void) | null = null;
  private id = ++jobs;
  private team: typeof crew;

  constructor(mat: RopeMaterial, kg: number, seeds: number[], taut = false) {
    const R = seeds.length, n = Math.min(R, threads());
    this.team = hire(n);
    this.state = { x: new Float32Array(3 * N * R), tension: new Float32Array(M * R), broken: new Uint8Array(M * R), peak: new Float32Array(R) };
    let made = 0;
    // a step is over when its slowest thread is; the threads answer in the order they are asked
    const open: { left: number; ms: number }[] = [], at = new Array(n).fill(0);
    let first = 0;
    this.team.forEach((c, w) => {
      const mine = seeds.map((_, r) => r).filter((r) => r % n === w);
      c.hear = (m) => {
        if (m.type === 'failed' && m.id < 0) { this.failed = true; return; }   // the thread itself
        if (m.id !== this.id) return;
        if (m.type === 'failed') { this.failed = true; return; }
        if (m.type === 'made') { this.ready = ++made === n; return; }
        const s = this.state;
        mine.forEach((r, i) => {
          s.x.set(m.x.subarray(3 * N * i, 3 * N * (i + 1)), 3 * N * r);
          s.tension.set(m.tension.subarray(M * i, M * (i + 1)), M * r);
          s.broken.set(m.broken.subarray(M * i, M * (i + 1)), M * r);
          s.peak[r] = m.peak[i];
        });
        const q = (open[at[w]++ - first] ??= { left: n, ms: 0 });
        q.ms = Math.max(q.ms, m.ms);
        if (--q.left === 0) { open.shift(); first++; this.busy--; this.done?.(q.ms); }
      };
      this.send(w, { type: 'make', id: this.id, key: mat.key, kg, seeds: mine.map((r) => seeds[r]), taut });
    });
  }

  private send(w: number, m: ToWall) { this.team[w].worker.postMessage(m); }
  private tell(m: ToWall) { this.team.forEach((_, w) => this.send(w, m)); }
  step(dt: number, n: number) { this.busy++; this.tell({ type: 'step', id: this.id, dt, n }); }
  lift() { this.tell({ type: 'lift', id: this.id }); }
  release() { this.tell({ type: 'release', id: this.id }); }
  destroy() { for (const c of this.team) c.hear = null; this.tell({ type: 'stop' }); }
}

export class GpuWall implements WallEngine {
  readonly where = 'GPU';
  ready = true; failed = false; busy = 0;
  state: WallState | null = null;
  done: ((ms: number) => void) | null = null;
  private gpu: ChainGPU; private one: Chain; private start: Float64Array;
  private gone = false; private queue = Promise.resolve();

  constructor(ctx: GpuContext, mat: RopeMaterial, kg: number, seeds: number[], strengths: Float64Array[], taut = false) {
    const net = ROPE[mat.key.replace(/_learned$/, '')];
    this.one = (taut ? tautRope : wallRope)(mat, kg, seeds[0]);
    this.start = Float64Array.from(this.one.x);
    this.gpu = new ChainGPU(ctx.device, ctx.net, this.one, ctx.model.nets[net],
      { ropes: seeds.length, netKey: net, family: ctx.model.index.families.indexOf(net), strengths, timing: true });
  }

  step(dt: number, n: number) {
    const t0 = performance.now();
    this.busy++;
    for (let i = 0; i < n; i++) this.gpu.step(dt, i, n);
    const read = this.gpu.readCopies();
    this.queue = this.queue.then(() => read).then((s) => {
      if (this.gone) return;
      this.state = s; this.busy--;
      // without timestamps: from the call to the answer (longer than the work, by the wait for both)
      this.done?.(Number.isNaN(s.ms) ? performance.now() - t0 : s.ms);
    }).catch((e) => { if (!this.gone) { console.error('wall', e); this.failed = true; } });
  }

  private whole() {
    const b = this.state?.broken, R = this.gpu.ropes;
    return Array.from({ length: R }, (_, r) => r).filter((r) => !b || !b.subarray(M * r, M * (r + 1)).includes(1));
  }
  private pin(on: boolean, copies: number[]) { this.gpu.setNode(M, this.one.mass[M], this.one.nodeR[M], on, 0, copies); }
  lift() { const w = this.whole(); this.gpu.place(this.start, 0, w); this.pin(true, w); }
  release() { this.pin(false, this.whole()); }
  destroy() { this.gone = true; void this.queue.then(() => this.gpu.destroy()); }
}

/** ms that a step of n such ropes takes on each computer while they catch their weights. A graphics card that
 *  needs less than `enough` settles it: the processor's threads take a second to start, and are not tried. */
export async function trial(ctx: GpuContext, mat: RopeMaterial, kg: number, n: number, enough: number): Promise<Record<Where, number>> {
  const seeds = Array.from({ length: n }, (_, r) => 1 + r), wait = () => new Promise((r) => setTimeout(r, 5));
  const time = async (e: WallEngine, more: (least: number, batches: number, ms: number) => boolean) => {
    let least = Infinity;
    try {
      for (const until = performance.now() + 8000; !e.ready; await wait()) if (e.failed || performance.now() > until) return Infinity;
      for (let b = 0, start = performance.now(); more(least, b, performance.now() - start); b++) {
        const ms = await new Promise<number>((r) => {
          const late = setTimeout(() => r(Infinity), 3000);
          e.done = (t) => { clearTimeout(late); r(t); };
          e.step(WALL_DT, 2);
        });
        least = Math.min(least, ms / 2);
      }
    } finally { e.destroy(); }
    return least;
  };
  const GPU = await time(new GpuWall(ctx, mat, kg, seeds, seeds.map((q) => tautRope(mat, kg, q).strength), true),
    (least, _, ms) => least > enough && ms < WAKE);
  if (GPU < enough) return { GPU, CPU: Infinity };
  return { GPU, CPU: await time(new CpuWall(mat, kg, seeds, true), (_, b) => b < 5) };       // (the first ones compile the code)
}
