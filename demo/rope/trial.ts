// Which computer is faster for the laboratory's ropes: a short trial on both, with ropes like the scene's
// that are just catching a weight. A strong graphics card wins even with one rope; in a small laptop
// the processor can be twice as fast (docs/notes.md, "The faster computer").
import { ChainGPU } from '../../src/gpu/chainGPU';
import { Chain } from './chain';
import { ROPE, type GpuContext } from './gpuChain';
import type { RopeMaterial } from './materials';
import { stepTogether } from './ropeContacts';

/** The processor is taken only when it needs less than this share of the graphics card's time. */
export const CLEARLY = 0.7;
/** ms of work a graphics card gets to show its speed: a big one that was idle takes some 300 ms to raise its
 *  clock, and is up to ten times slower until then. */
export const WAKE = 600;
const MOST = 8;           // ms per step: on the page's own thread more than this would cost pictures
const DT = 1 / 240, STEPS = 3;

function catching(mats: RopeMaterial[], n: number) {
  return mats.map((mat, j) => {
    const c = new Chain(mat, Array.from({ length: n }, (_, i) => [j, 4 - 1.5 * i / (n - 1), 0]), 1);
    c.pin(0); c.hang(n - 1, 60);
    c.strength.fill(Infinity);
    for (let i = 0; i < n; i++) c.v[3 * i + 1] = -1.5 * i / (n - 1);
    return c;
  });
}

/** True if ropes of these materials, n nodes each, had better be computed on the processor. */
export async function processorIsFaster(ctx: GpuContext, mats: RopeMaterial[], n: number) {
  // the second round counts: in the first the code is compiled and the laws fill their tables
  let cpu = Infinity;
  for (let round = 0; round < 2; round++) {
    const c = catching(mats, n);
    cpu = Infinity;
    for (let b = 0; b < 2; b++) {
      const t0 = performance.now();
      for (let s = 0; s < STEPS; s++) if (c.length > 1) stepTogether(c, DT); else c[0].step(DT);
      cpu = Math.min(cpu, (performance.now() - t0) / STEPS);
    }
  }
  if (cpu > MOST) return false;
  const keys = mats.map((m) => ROPE[m.key.replace(/_learned$/, '')]);
  const g = new ChainGPU(ctx.device, ctx.net, catching(mats, n), keys.map((k) => ctx.model.nets[k]),
    { ropes: 1, netKey: keys, family: keys.map((k) => ctx.model.index.families.indexOf(k)) });
  let gpu = Infinity;
  for (const start = performance.now(); cpu < CLEARLY * gpu && performance.now() - start < WAKE;) {
    const t0 = performance.now();
    for (let s = 0; s < STEPS; s++) g.step(DT);
    await ctx.device.queue.onSubmittedWorkDone();
    gpu = Math.min(gpu, (performance.now() - t0) / STEPS);
  }
  g.destroy();
  if (import.meta.env.DEV) console.info(`trial, ${mats.length} x ${n} nodes: CPU ${cpu.toFixed(1)}, GPU ${gpu.toFixed(1)} ms a step`);
  return cpu < CLEARLY * gpu;
}
