// Part of the CPU/GPU check page: different ropes in one GPU workgroup (src/gpu/chainGPU.ts, parts).
// Ropes that share a workgroup without touching have to move as they do alone, and ropes that touch as
// the CPU chains do with contact between them (demo/rope/ropeContacts.ts, tools/cross_test.ts).
import { ChainGPU } from '../src/gpu/chainGPU';
import type { RopeNetGPU } from '../src/gpu/ropeNetGPU';
import type { RopeModel } from '../src/material/ropeNet';
import { Chain, closest } from './rope/chain';
import type { RopeMaterial } from './rope/materials';
import { ropeGap, stepTogether } from './rope/ropeContacts';

const H = 1 / 60;
const line = (N: number, a: number[], b: number[]) => Array.from({ length: N }, (_, i) => a.map((v, d) => v + (b[d] - v) * i / (N - 1)));

export async function crossCheck(device: GPUDevice, net: RopeNetGPU, model: RopeModel, mats: RopeMaterial[], names: Record<string, string>, log: (s: string) => void) {
  const mat = (k: string) => mats.find((m) => m.key === `${k}_learned`)!;
  const join = (chains: Chain[]) => {
    const keys = chains.map((c) => names[c.mat.key]);
    return new ChainGPU(device, net, chains, keys.map((k) => model.nets[k]), { ropes: 1, netKey: keys, family: keys.map((k) => model.index.families.indexOf(k)) });
  };
  const out: Record<string, number[]> = {};

  // four ropes side by side, each catching a weight; together and one by one
  const KG: [string, number][] = [['nylon', 60], ['polyester', 60], ['steel', 60], ['shockcord', 3]];
  const four = () => KG.map(([k, kg], q) => {
    const N = 41 + 8 * q, c = new Chain(mat(k), line(N, [0.8 * q, 4, 0], [0.8 * q, 2, 0]), 3 + q);   // different node counts
    c.pin(0); c.hang(N - 1, kg); c.selfGap = c.mat.diameter;
    for (let i = 0; i < N; i++) c.v[3 * i + 1] = -1.5 * i / (N - 1);
    return c;
  });
  const all = join(four()), alone = four().map((c) => join([c]));
  let far = [0, 0, 0, 0];
  for (let s = 0; s < 120; s++) {
    all.step(H); for (const g of alone) g.step(H);
    if (s % 5) continue;
    const a = await all.readAll();
    for (let q = 0; q < 4; q++) { const b = await alone[q].read(); far = far.map((d, k) => (k === q ? b.x.reduce((m, v, i) => Math.max(m, Math.abs(v - a[q].x[i])), d) : d)); }
  }
  const pa = (await all.readAll()).map((r) => r.peak), pb = await Promise.all(alone.map(async (g) => (await g.read()).peak));
  KG.forEach(([k], q) => {
    out[`alone_${k}`] = [pa[q], pb[q], far[q]];
    log(`${k} beside three other ropes in one workgroup / alone: peak ${(pa[q] / 1e3).toFixed(3)} / ${(pb[q] / 1e3).toFixed(3)} kN, nodes at most ${(far[q] * 1e3).toFixed(2)} mm apart over 2 s`);
  });
  const time = async (gs: ChainGPU[]) => {
    await device.queue.onSubmittedWorkDone();
    const t0 = performance.now();
    for (let s = 0; s < 60; s++) for (const g of gs) g.step(H);
    await device.queue.onSubmittedWorkDone();
    return (performance.now() - t0) / 60;
  };
  out.time = [await time([all]), await time(alone)];
  log(`the four ropes, 1/60 s: ${out.time[0].toFixed(2)} ms in one workgroup, ${out.time[1].toFixed(2)} ms in one each`);
  all.destroy(); for (const g of alone) g.destroy();

  // touching: a hand pulls a rope against a loaded one; a rope swings into a loaded one
  for (const [name, ka, kb] of [['press', 'nylon', 'polyester'], ['press', 'steel', 'steel'], ['press', 'polyester', 'shockcord'], ['throw', 'nylon', 'steel'], ['throw', 'steel', 'nylon']] as const) {
    const N = 61;
    const mk = () => {
      const A = new Chain(mat(ka), line(N, [0, 3, 0], [0, 1, 0]), 1); A.pin(0); A.hang(N - 1, 50);
      const B = new Chain(mat(kb), name === 'press' ? line(N, [0.5, 2, -1], [0.5, 2, 1]) : line(N, [0.6, 3, 0.003], [2.2, 2, -0.003]), 2); B.pin(0);
      for (const c of [A, B]) c.selfGap = 2 * Math.max(c.mat.diameter, 0.006);
      return [A, B];
    };
    const cpu = mk(), g = join(mk()), gap = ropeGap(cpu[0], cpu[1]), o = [0, 0, 0, 0, 0];
    const near = (x: ArrayLike<number>, y: ArrayLike<number>) => {
      let d = Infinity;
      for (let i = 0; i < N - 1; i++) for (let j = 0; j < N - 1; j++) { closest(x, 3 * i, 3 * j, o, y); d = Math.min(d, Math.hypot(o[2], o[3], o[4])); }
      return d / gap;
    };
    const lo = [Infinity, Infinity], end = [0, 0], mid = [0, 0];
    const T = name === 'press' ? 150 : 100;
    for (let s = 0; s < T; s++) {
      if (name === 'press' && s >= 12) {
        const to = [0.5 - 1.6 * Math.min(1, (s * H - 0.2) / 1), 2, 1], start = s === 12;
        if (start) cpu[1].grab(N - 1);
        g.hold(N - 1, start ? cpu[1].heldTarget : to, start, 1);
        if (!start) cpu[1].heldTarget = to;
      }
      stepTogether(cpu, H); g.step(H);
      const r = await g.readAll();
      [[cpu[0].x, cpu[1].x], [r[0].x, r[1].x]].forEach(([x, y], q) => {
        const d = near(x, y); lo[q] = Math.min(lo[q], d);
        if (s >= T - 30) { end[q] += d / 30; mid[q] += x[3 * 30] / 30; }
      });
    }
    const pk = (await g.readAll()).map((r) => r.peak);
    out[`${name}_${ka}_${kb}`] = [...lo, ...end, ...mid, cpu[0].peak, pk[0], cpu[1].peak, pk[1]];
    log(`${kb} ${name === 'press' ? 'pulled by hand against' : 'swung into'} loaded ${ka}: nearest CPU ${lo[0].toFixed(2)}, GPU ${lo[1].toFixed(2)} of the gap (last 0.5 s ${end.map((v) => v.toFixed(2)).join(' / ')}); `
      + `middle of the loaded rope at x ${mid.map((v) => (v * 1e3).toFixed(0)).join(' / ')} mm; peaks ${[cpu[0].peak, pk[0]].map((v) => (v / 1e3).toFixed(2)).join(' / ')} and ${[cpu[1].peak, pk[1]].map((v) => (v / 1e3).toFixed(2)).join(' / ')} kN`);
    g.destroy();
  }

  // one weight pushed into its neighbour's by hand (tools/box_push.ts): level, and set down on it
  for (const [ka, kb, speed, up] of [['nylon', 'nylon', 1, 0], ['polyester', 'polyester', 1, 0.3], ['steel', 'polyester', 3, 0.1], ['nylon', 'steel', 1, 0.3]] as const) {
    const N = 61, e = 3 * (N - 1);
    const mk = () => [ka, kb].map((k, j) => {
      const c = new Chain(mat(k), line(N, [0.8 * j, 3.2, 0], [0.8 * j, 1.2, 0]), 1 + j);
      c.pin(0); c.hang(N - 1, 30); c.selfGap = 2 * Math.max(c.mat.diameter, 0.006);
      return c;
    });
    const cpu = mk(), g = join(mk());
    let apart = 0, r = await g.readAll();
    for (let s = 0; s < 150; s++) {
      if (s >= 30) {
        const q = (s - 30) * H * speed, to = [Math.min(1.2, q), 1.2 + up * Math.min(1, q / 0.4), 0], start = s === 30;
        if (start) cpu[0].grab(N - 1); else cpu[0].heldTarget = to;
        g.hold(N - 1, cpu[0].heldTarget, start, 0);
      }
      stepTogether(cpu, H); g.step(H);
      r = await g.readAll();
      for (const q of [0, 1]) apart = Math.max(apart, Math.hypot(...[0, 1, 2].map((d) => cpu[q].x[e + d] - r[q].x[e + d])));
    }
    out[`boxes_${ka}_${kb}_${speed}_${up}`] = [apart, cpu[0].peak, r[0].peak, cpu[1].peak, r[1].peak];
    log(`${ka}'s 30 kg pushed into ${kb}'s at ${speed} m/s, ${up * 100} cm up: weights at most ${(apart * 1e3).toFixed(1)} mm apart CPU / GPU; peaks `
      + `${[cpu[0].peak, r[0].peak].map((v) => (v / 1e3).toFixed(2)).join(' / ')} and ${[cpu[1].peak, r[1].peak].map((v) => (v / 1e3).toFixed(2)).join(' / ')} kN`);
    g.destroy();
  }
  return out;
}
