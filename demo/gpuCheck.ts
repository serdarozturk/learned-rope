// Development check (gpu-check.html): the GPU network evaluator against the CPU one
// (src/material/ropeNet.ts, float64) on the exported test rows and on random inputs, and its
// speed. Results go to the page and to window.gpuCheck.
import { crossCheck } from './crossCheck';
import { loadRopeModel } from '../src/material/ropeNet';
import { NET_OUT, RopeNetGPU } from '../src/gpu/ropeNetGPU';
import { ChainGPU } from '../src/gpu/chainGPU';
import { Chain, G, closest } from './rope/chain';
import type { RopeMaterial } from './rope/materials';
import { loadLearnedMaterials } from './rope/learned';
import { dropShape } from './rope/dropShape';

const out = document.getElementById('out')!;
const lines: string[] = [];
const log = (s: string) => { lines.push(s); out.textContent = lines.join('\n'); };

const adapter = await navigator.gpu?.requestAdapter();
if (!adapter) throw new Error('no WebGPU adapter');
const device = await adapter.requestDevice({
  requiredLimits: { maxComputeWorkgroupStorageSize: Math.min(32768, adapter.limits.maxComputeWorkgroupStorageSize) },
});
const model = await loadRopeModel(import.meta.env.BASE_URL + 'model/');
const gpu = new RopeNetGPU(device, model.index, model.weights);
log(`batch ${gpu.batch} per workgroup`);

const NIN = 23;

async function run(key: string, inputs: Float32Array<ArrayBuffer>, n: number, repeat = 1) {
  const inBuf = device.createBuffer({ size: inputs.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(inBuf, 0, inputs);
  const outBuf = device.createBuffer({ size: n * NET_OUT * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size: n * NET_OUT * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  await device.queue.onSubmittedWorkDone();
  const t0 = performance.now();
  for (let r = 0; r < repeat; r++) {
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    gpu.encode(pass, key, inBuf, outBuf, n);
    pass.end();
    device.queue.submit([enc.finish()]);
  }
  await device.queue.onSubmittedWorkDone();
  const ms = (performance.now() - t0) / repeat;
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(outBuf, 0, read, 0, n * NET_OUT * 4);
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const res = new Float32Array(read.getMappedRange().slice(0));
  read.unmap();
  inBuf.destroy(); outBuf.destroy(); read.destroy();
  return { res, ms };
}

const result: Record<string, unknown> = {};
(window as unknown as { gpuPartial: unknown }).gpuPartial = result;   // readable while it runs
let rnd = 12345;
const rand = () => ((rnd = (rnd * 1103515245 + 12345) >>> 0) / 4294967296);

for (const [key, net] of Object.entries(model.nets)) {
  const info = net.info;
  // the exported test rows, then random inputs over the trained range
  const nTest = info.test.length, nRand = 2000, n = nTest + nRand;
  const inputs = new Float32Array(n * NIN);
  const x = new Float64Array(3), c = new Float64Array(net.nCtx);
  for (let k = 0; k < n; k++) {
    if (k < nTest) { x.set(info.test[k].x); c.set(info.test[k].c.slice(0, net.nCtx)); }   // c also holds the one-hot
    else {
      x[0] = 1.4 * rand(); x[1] = 2 * rand() - 1; x[2] = 2 * rand() - 1;
      for (let i = 0; i < net.nCtx; i++) c[i] = rand() * (i < 3 ? 1.2 : 1);
    }
    inputs.set(net.setInput(x, c), k * NIN);
  }
  const { res } = await run(key, inputs, n);
  const dg = new Float64Array(3), u = new Float64Array(2);
  let eG = 0, eDg = 0, eU = 0, eTest = 0, sDg = 0;
  for (let k = 0; k < n; k++) {
    const inp = inputs.subarray(k * NIN, k * NIN + NIN);
    for (let i = 0; i < 3; i++) x[i] = inp[i];
    for (let i = 0; i < net.nCtx; i++) c[i] = inp[3 + i];
    net.setInput(x, c);
    const g = net.energyGrad(dg);
    net.util(u);
    const o = k * NET_OUT;
    eG = Math.max(eG, Math.abs(res[o] - g));
    for (let i = 0; i < 3; i++) { eDg = Math.max(eDg, Math.abs(res[o + 1 + i] - dg[i])); sDg = Math.max(sDg, Math.abs(dg[i])); }
    eU = Math.max(eU, Math.abs(res[o + 4] - u[0]), Math.abs(res[o + 5] - u[1]));
    if (k < nTest) eTest = Math.max(eTest, Math.abs(res[o + 1] - info.test[k].dg[0]));
  }
  result[key] = { g: eG, dg: eDg, dgScale: sDg, util: eU, testDg0: eTest };
  log(`${key}: max |GPU - CPU| g ${eG.toExponential(1)}, dg ${eDg.toExponential(1)} (largest |dg| ${sDg.toFixed(2)}), util ${eU.toExponential(1)}; test rows dg0 ${eTest.toExponential(1)}`);
}

// speed: one rope, warm-up, then the mean over 20 submissions
const timing: Record<number, number> = {};
for (const n of [1360, 16384, 65536]) {
  const inputs = new Float32Array(n * NIN);
  for (let k = 0; k < inputs.length; k++) inputs[k] = rand();
  await run('rope3', inputs, n, 2);
  const { ms } = await run('rope3', inputs, n, 20);
  timing[n] = ms;
  log(`${n} evaluations: ${ms.toFixed(3)} ms (${(1000 * ms / n).toFixed(3)} µs each)`);
}
result.timing = timing;
result.batch = gpu.batch;

// ---- the chain: drop test on the CPU (demo/rope/chain.ts) and on the GPU ----
const mats = await loadLearnedMaterials();
const ROPE: Record<string, string> = { nylon_learned: 'rope3', polyester_learned: 'braid', steel_learned: 'steel', shockcord_learned: 'elastic' };

// different ropes in one workgroup; /gpu-check.html?only=cross stops after it
result.cross = await crossCheck(device, gpu, model, mats, ROPE, log);
if (location.search.includes('only=cross')) { log('tamam'); await new Promise(() => {}); }

// slack: from a loose loop (the drop scene's start) instead of a straight rope already at speed. With
// short segments the falling slack rope folds; how the folds open decides the rebound (Chain.foldStop)
function dropChain(mat: RopeMaterial, kg: number, fall: number, L: number, slack = false) {
  const N = 81, top = 4;   // the weight stays off the ground
  const pts = slack ? dropShape(0, top, L, fall, N) : Array.from({ length: N }, (_, i) => [0, top - (L * i) / (N - 1), 0]);
  const chain = new Chain(mat, pts, 7);
  chain.pin(0);
  chain.hang(N - 1, kg);
  chain.groundFriction = 0;
  for (let k = 0; k < N - 1; k++) chain.strength[k] = Infinity;
  const v0 = slack ? 0 : Math.sqrt(2 * G * fall);
  for (let i = 0; i < N; i++) chain.v[3 * i + 1] = -v0 * (i / (N - 1));
  return chain;
}

interface Trace { peak: number; tPeak: number; yMax: number; rebound: number; T: number[] }
function summarize(T: number[], y: number[], dt: number): Trace {
  let peak = 0, tPeak = 0, yMax = 0, rebound = 0, past = false;
  for (let s = 0; s < T.length; s++) {
    if (T[s] > peak) { peak = T[s]; tPeak = (s + 1) * dt; }
    if (y[s] > yMax) yMax = y[s];
    if (y[s] < yMax - 1e-4) past = true;
    if (past) rebound = Math.max(rebound, yMax - y[s]);
  }
  return { peak, tPeak, yMax, rebound, T };
}

const dt = 1 / 600, steps = 900;
const chainRes: Record<string, unknown> = {};
for (const [key, kg, fall, L] of [['nylon_learned', 80, 1.3, 2.6], ['steel_learned', 80, 0.05, 2.6], ['polyester_learned', 80, 1.3, 2.6], ['nylon_learned', 43.6, 0.8, 0.8]] as const) {
  const slack = L < 1;
  const mat = mats.find((m) => m.key === key)!;
  const cpu = dropChain(mat, kg, fall, L, slack);
  const N = cpu.n;
  const gpuChain = new ChainGPU(device, gpu, dropChain(mat, kg, fall, L, slack), model.nets[ROPE[key]], {
    ropes: 1, netKey: ROPE[key], family: model.index.families.indexOf(ROPE[key]),
  });
  const y0 = cpu.x[3 * (N - 1) + 1];
  const Tc: number[] = [], yc: number[] = [], Tg: number[] = [], yg: number[] = [];
  const t0 = performance.now();
  for (let s = 0; s < steps; s++) { cpu.step(dt); Tc.push(cpu.tension[0]); yc.push(y0 - cpu.x[3 * (N - 1) + 1]); }
  const tCpu = performance.now() - t0;
  let items = 0;
  for (let s = 0; s < steps; s++) {
    gpuChain.step(dt);
    const r = await gpuChain.read();
    Tg.push(r.tension[0]); yg.push(y0 - r.x[3 * (N - 1) + 1]);
    items = r.itemsTotal;
  }
  const a = summarize(Tc, yc, dt), b = summarize(Tg, yg, dt);
  let dT = 0;
  for (let s = 0; s < steps; s++) dT = Math.max(dT, Math.abs(Tc[s] - Tg[s]));
  const series = Array.from({ length: steps / 6 }, (_, i) => [((i * 6 + 1) * dt * 1e3).toFixed(0), (Tc[i * 6] / 1e3).toFixed(2), (Tg[i * 6] / 1e3).toFixed(2), yc[i * 6].toFixed(4), yg[i * 6].toFixed(4)].join(' '));
  // every step around the peaks
  const s0 = Math.max(0, Math.round(Math.min(a.tPeak, b.tPeak) / dt) - 25), s1 = Math.min(steps, Math.round(Math.max(a.tPeak, b.tPeak) / dt) + 15);
  const near = Array.from({ length: s1 - s0 }, (_, i) => [((s0 + i + 1) * dt * 1e3).toFixed(1), (Tc[s0 + i] / 1e3).toFixed(3), (Tg[s0 + i] / 1e3).toFixed(3), yc[s0 + i].toFixed(5), yg[s0 + i].toFixed(5)].join(' '));
  chainRes[slack ? key + '_slack' : key] = { cpu: { ...a, T: undefined }, gpu: { ...b, T: undefined }, maxDiffT: dT, cpuMsPerStep: tCpu / steps, items, series, near };
  log(`${key} ${kg} kg ${fall} m${slack ? ` slack, ${L} m rope` : ''}: peak CPU ${(a.peak / 1e3).toFixed(3)} kN @${(a.tPeak * 1e3).toFixed(0)} ms, GPU ${(b.peak / 1e3).toFixed(3)} kN @${(b.tPeak * 1e3).toFixed(0)} ms; drop ${a.yMax.toFixed(4)} / ${b.yMax.toFixed(4)} m; rebound ${a.rebound.toFixed(3)} / ${b.rebound.toFixed(3)} m; max |dT| ${(dT / 1e3).toFixed(3)} kN; CPU ${(tCpu / steps).toFixed(2)} ms/step; GPU net evaluations ${items} (${(items / steps / 24).toFixed(0)} per substep)`);
  gpuChain.destroy();
}
result.chain = chainRes;

// ---- settling and the hand: a block ramped onto a hanging 2 m rope (1 s), left 2 s, then the
// hand pulls node 40 sideways 0.5 m at 2 m/s; CPU and GPU, top tension band per 0.5 s ----
const handRes: Record<string, unknown> = {};
for (const [key, kg] of [['steel_learned', 1000], ['steel_learned', 225], ['nylon_learned', 225], ['polyester_learned', 225]] as const) {
  const mat = mats.find((m) => m.key === key)!;
  const mk = () => {
    const c = new Chain(mat, Array.from({ length: 81 }, (_, i) => [0, 3.2 - (2 * i) / 80, 0]), 3);
    c.pin(0);
    return c;
  };
  const cpu = mk();
  const g = new ChainGPU(device, gpu, mk(), model.nets[ROPE[key]], { ropes: 1, netKey: ROPE[key], family: model.index.families.indexOf(ROPE[key]) });
  const h = 1 / 60;
  const bands: string[] = [];
  let lo = [Infinity, Infinity], hi = [0, 0], peak = [0, 0];
  let g0: number[] = [];
  for (let s = 0; s < 300; s++) {
    const m = kg * Math.min(1, s / 60);
    cpu.hang(80, m);
    g.setNode(80, cpu.mass[80], cpu.nodeR[80], false);
    if (s === 180) {
      cpu.grab(40);
      g0 = [...cpu.heldTarget];
      g.hold(40, g0, true);
    }
    if (s >= 180) {
      const tgt = [g0[0] + Math.min((s - 180) * h * 2, 0.5), g0[1], g0[2]];
      cpu.heldTarget = tgt;
      g.hold(40, tgt);
    }
    cpu.step(h); g.step(h);
    const r = await g.read();
    const tc = cpu.tension[0], tg = r.tension[0];
    lo = [Math.min(lo[0], tc), Math.min(lo[1], tg)]; hi = [Math.max(hi[0], tc), Math.max(hi[1], tg)];
    peak = [Math.max(peak[0], ...cpu.tension), Math.max(peak[1], ...r.tension)];
    if ((s + 1) % 30 === 0) {
      bands.push(`${((s + 1) * h).toFixed(1)}s ${(lo[0] / 1e3).toFixed(2)}..${(hi[0] / 1e3).toFixed(2)} / ${(lo[1] / 1e3).toFixed(2)}..${(hi[1] / 1e3).toFixed(2)}`);
      lo = [Infinity, Infinity]; hi = [0, 0];
    }
  }
  const r = await g.read();
  const dx = Math.hypot(cpu.x[120] - r.x[120], cpu.x[121] - r.x[121], cpu.x[122] - r.x[122]);
  handRes[`${key}_${kg}`] = { bands, peak, dx };
  log(`${key} ${kg} kg, settle then hand: top tension CPU / GPU (kN): ${bands.join(' | ')}; peak ${(peak[0] / 1e3).toFixed(2)} / ${(peak[1] / 1e3).toFixed(2)} kN; held node apart ${(1000 * dx).toFixed(1)} mm`);
  g.destroy();
}
result.hand = handRes;

// ---- break over a bar (tools/bar_test.ts): a U round a frictionless bar on a 161-node chain
// (12.5 mm segments: node contacts resolve a bar of about two segments or more; 6 mm nylon at
// D/d 4 and 8, 5 mm steel at D/d 8 and 16), the block rising from 1.5 % to 1.3 MBL over 12 s;
// break load, segment and strength factor ----
const barRes: Record<string, unknown> = {};
// bending: clamped cantilevers sagging under their own weight (tools/cantilever_test.ts)
const cantRes: Record<string, number[]> = {};
for (const [key, L] of [['steel_learned', 0.6], ['polyester_learned', 0.4], ['nylon_learned', 0.2]] as const) {
  const mat = mats.find((m) => m.key === key)!;
  const nSeg = Math.round(L / 0.0333) + 1, dl = L / (nSeg - 1);
  const mk = () => {
    const c = new Chain(mat, Array.from({ length: nSeg + 1 }, (_, i) => [(i - 1) * dl, 1, 0]), 1);
    c.pin(0); c.pin(1); c.drag = 8;
    return c;
  };
  const cpu = mk();
  const g = new ChainGPU(device, gpu, mk(), model.nets[ROPE[key]], { ropes: 1, netKey: ROPE[key], family: model.index.families.indexOf(ROPE[key]) });
  for (let s = 0; s < 360; s++) { cpu.step(1 / 60); g.step(1 / 60); }
  const r = await g.read();
  cantRes[key] = [1 - cpu.x[3 * nSeg + 1], 1 - r.x[3 * nSeg + 1]];
  log(`${key} cantilever ${L} m: tip drop CPU ${(cantRes[key][0] * 1e3).toFixed(2)} mm, GPU ${(cantRes[key][1] * 1e3).toFixed(2)} mm`);
  g.destroy();
}
result.cantilever = cantRes;

// 161 nodes (12.5 mm segments) as tools/bar_test.ts; 81 nodes (25 mm) for thin bars, which the
// chain holds with segments wrapped round them
for (const [key, Dd, BN] of [['nylon_learned', 4, 161], ['nylon_learned', 8, 161], ['steel_learned', 8, 161], ['steel_learned', 16, 161],
  ['nylon_learned', 2, 81], ['steel_learned', 2, 81], ['steel_learned', 4, 81]] as const) {
  const mat = mats.find((m) => m.key === key)!;
  const rr = mat.diameter / 2, bar = { x: 0, y: 2.6, r: Dd * rr, z0: -0.6, z1: 0.6, mu: 0 };
  const R = bar.r + rr + 0.001, P: number[][] = [[-R, 1.6], [-R, bar.y]];
  for (let a = 1; a <= 48; a++) { const th = Math.PI - Math.PI * a / 48; P.push([R * Math.cos(th), bar.y + R * Math.sin(th)]); }
  P.push([R, bar.y - 1.0]);
  const len = 2 + Math.PI * R;
  const at = (t: number) => {
    for (let j = 0; j + 1 < P.length; j++) {
      const L = Math.hypot(P[j + 1][0] - P[j][0], P[j + 1][1] - P[j][1]);
      if (t <= L || j + 2 === P.length) { const u = t / L; return [P[j][0] + (P[j + 1][0] - P[j][0]) * u, P[j][1] + (P[j + 1][1] - P[j][1]) * u, 0]; }
      t -= L;
    }
    return [0, 0, 0];
  };
  const mk = () => {
    const c = new Chain(mat, Array.from({ length: BN }, (_, i) => at(i * len / (BN - 1))), 1);
    c.addBar(bar); c.pin(0);
    return c;
  };
  const cpu = mk();
  const g = new ChainGPU(device, gpu, mk(), model.nets[ROPE[key]], { ropes: 1, netKey: ROPE[key], family: model.index.families.indexOf(ROPE[key]) });
  const top = 1.3 * mat.mbl / 9.81;
  let gBreak = NaN, gSeg = -1, gBf = 1, gPeak = 0, minBf = [1, 1];
  for (let s = 0; s < 12 * 60 + 120; s++) {
    cpu.hang(BN - 1, top * (0.015 + 0.985 * Math.min(1, s / 60 / 12)));
    g.setNode(BN - 1, cpu.mass[BN - 1], cpu.nodeR[BN - 1], false);
    if (cpu.brokeAt < 0) cpu.step(1 / 60);
    if (gSeg < 0) {
      g.step(1 / 60);
      const r = await g.read();
      const k = r.broken.findIndex((b) => b > 0);
      if (k >= 0) { gBreak = gPeak; gSeg = k; gBf = r.bend[k]; }
      else { gPeak = Math.max(gPeak, ...r.tension); minBf[1] = Math.min(minBf[1], ...r.bend); }
    }
    if (cpu.brokeAt < 0) minBf[0] = Math.min(minBf[0], ...cpu.bendFactor);
    if (cpu.brokeAt >= 0 && gSeg >= 0) break;
  }
  barRes[`${key}_${Dd}_${BN}`] = { cpu: [cpu.peakBeforeBreak, cpu.brokeAt, minBf[0]], gpu: [gBreak, gSeg, minBf[1]] };
  log(`${key} over a bar D/d ${Dd} (${BN} nodes): break CPU ${(cpu.peakBeforeBreak / 1e3).toFixed(2)} kN at seg ${cpu.brokeAt}, GPU ${(gBreak / 1e3).toFixed(2)} kN at seg ${gSeg} (bend factor ${gBf.toFixed(2)}); ` +
    `smallest strength factor on the bar CPU ${minBf[0].toFixed(3)} / GPU ${minBf[1].toFixed(3)}; MBL ${(mat.mbl / 1e3).toFixed(2)} kN`);
  g.destroy();
}
result.bar = barRes;

// capstan friction (tools/capstan_test.ts): a rope over a 3 cm bar (mu 0.2, e^(mu pi) 1.87), half a
// turn, 20 kg on one leg and 1.5x (holds) or 2.1x (slides) on the other: equal weights for 2 s,
// the heavy one raised over 1 s, then the heavy weight's drop over 2 s and the leg tension ratio
const capRes: Record<string, number[]> = {};
for (const [key, ratio] of [['steel_learned', 1.5], ['steel_learned', 2.1], ['nylon_learned', 1.5], ['nylon_learned', 2.1]] as const) {
  const mat = mats.find((m) => m.key === key)!;
  const N = 161, M2 = 20, LEG = 2, bar = { x: 0, y: 6, r: 0.03, z0: -0.6, z1: 0.6, mu: 0.2 };
  const R = bar.r + mat.diameter / 2 + 0.001, P: number[][] = [[-R, bar.y - LEG], [-R, bar.y]];
  for (let a = 1; a <= 24; a++) { const th = Math.PI - Math.PI * a / 24; P.push([R * Math.cos(th), bar.y + R * Math.sin(th)]); }
  P.push([R, bar.y - LEG]);
  const seg: number[] = [0];
  for (let j = 1; j < P.length; j++) seg.push(seg[j - 1] + Math.hypot(P[j][0] - P[j - 1][0], P[j][1] - P[j - 1][1]));
  const len = seg[seg.length - 1];
  const at = (t: number) => {
    let j = 1;
    while (j < P.length - 1 && seg[j] < t) j++;
    const u = (t - seg[j - 1]) / (seg[j] - seg[j - 1]);
    return [P[j - 1][0] + (P[j][0] - P[j - 1][0]) * u, P[j - 1][1] + (P[j][1] - P[j - 1][1]) * u, 0];
  };
  const mk = () => {
    const c = new Chain(mat, Array.from({ length: N }, (_, i) => at(i * len / (N - 1))), 1);
    c.addBar(bar); c.drag = 0; c.hang(0, M2); c.hang(N - 1, M2);
    return c;
  };
  const cpu = mk();
  const g = new ChainGPU(device, gpu, mk(), model.nets[ROPE[key]], { ropes: 1, netKey: ROPE[key], family: model.index.families.indexOf(ROPE[key]) });
  let y0 = [0, 0];
  for (let s = 0; s < 300; s++) {
    if (s < 180) {
      cpu.hang(N - 1, M2 * (1 + (ratio - 1) * Math.max(0, Math.min(1, (s - 120) / 60))));
      g.setNode(N - 1, cpu.mass[N - 1], cpu.nodeR[N - 1], false);
    }
    if (s === 180) y0 = [cpu.x[3 * (N - 1) + 1], (await g.read()).x[3 * (N - 1) + 1]];
    cpu.step(1 / 60); g.step(1 / 60);
  }
  const r = await g.read();
  capRes[`${key}_${ratio}`] = [y0[0] - cpu.x[3 * (N - 1) + 1], y0[1] - r.x[3 * (N - 1) + 1],
    cpu.tension[N - 2] / cpu.tension[0], r.tension[N - 2] / r.tension[0]];
  const v = capRes[`${key}_${ratio}`];
  log(`${key} capstan, weights ${ratio} : 1 on a 3 cm bar (mu 0.2, holds below 1.87): heavy weight drop in 2 s CPU ${(v[0] * 1e3).toFixed(1)} mm, ` +
    `GPU ${(v[1] * 1e3).toFixed(1)} mm; leg tension ratio CPU ${v[2].toFixed(2)}, GPU ${v[3].toFixed(2)}`);
  g.destroy();
}
result.capstan = capRes;

// the same round a vertical pole (tools/pole_test.ts): 1.5 turns on a 10 cm pole (mu 0.2,
// e^(mu phi) 6.59), both legs level to a frictionless pulley and down to 20 kg and 4x (holds) or
// 9x (slides)
const poleRes: Record<string, number[]> = {};
for (const [key, ratio] of [['steel_learned', 4], ['steel_learned', 9], ['nylon_learned', 4], ['nylon_learned', 9]] as const) {
  const mat = mats.find((m) => m.key === key)!;
  const N = 201, M2 = 20, LEG = 2, LB = 0.8, Y0 = 6, PHI = 3 * Math.PI;
  const rr = mat.diameter / 2, Rp = 0.05 + rr + 0.001, Rb = 0.03 + rr + 0.001;
  const pole = { x: 0, y: 0, r: 0.05, z0: 0, z1: 10, mu: 0.2, vertical: true };
  const pulley = { x: -LB, y: Y0 - Rb, r: 0.03, z0: -0.5, z1: 0.5, mu: 0 };
  const P: number[][] = [[-LB - Rb, Y0 - Rb - LEG, Rp], [-LB - Rb, Y0 - Rb, Rp]];
  for (let a = 1; a <= 8; a++) { const th = Math.PI - Math.PI / 2 * a / 8; P.push([-LB + Rb * Math.cos(th), Y0 - Rb + Rb * Math.sin(th), Rp]); }
  for (let a = 0; a <= 72; a++) { const th = Math.PI / 2 - PHI * a / 72; P.push([Rp * Math.cos(th), Y0, Rp * Math.sin(th)]); }
  for (let a = 0; a <= 8; a++) { const th = Math.PI / 2 + Math.PI / 2 * a / 8; P.push([-LB + Rb * Math.cos(th), Y0 - Rb + Rb * Math.sin(th), -Rp]); }
  P.push([-LB - Rb, Y0 - Rb - LEG, -Rp]);
  const seg: number[] = [0];
  for (let j = 1; j < P.length; j++) seg.push(seg[j - 1] + Math.hypot(P[j][0] - P[j - 1][0], P[j][1] - P[j - 1][1], P[j][2] - P[j - 1][2]));
  const len = seg[seg.length - 1];
  const at = (t: number) => {
    let j = 1;
    while (j < P.length - 1 && seg[j] < t) j++;
    const u = (t - seg[j - 1]) / (seg[j] - seg[j - 1]);
    return [0, 1, 2].map((d) => P[j - 1][d] + (P[j][d] - P[j - 1][d]) * u);
  };
  const mk = () => {
    const c = new Chain(mat, Array.from({ length: N }, (_, i) => at(i * len / (N - 1))), 1);
    c.addBar(pole); c.addBar(pulley); c.drag = 0; c.hang(0, M2); c.hang(N - 1, M2);
    return c;
  };
  const cpu = mk();
  const g = new ChainGPU(device, gpu, mk(), model.nets[ROPE[key]], { ropes: 1, netKey: ROPE[key], family: model.index.families.indexOf(ROPE[key]) });
  let y0 = [0, 0];
  for (let s = 0; s < 300; s++) {
    if (s < 180) {
      cpu.hang(N - 1, M2 * (1 + (ratio - 1) * Math.max(0, Math.min(1, (s - 120) / 60))));
      g.setNode(N - 1, cpu.mass[N - 1], cpu.nodeR[N - 1], false);
    }
    if (s === 180) y0 = [cpu.x[3 * (N - 1) + 1], (await g.read()).x[3 * (N - 1) + 1]];
    cpu.step(1 / 60); g.step(1 / 60);
  }
  const r = await g.read();
  poleRes[`${key}_${ratio}`] = [y0[0] - cpu.x[3 * (N - 1) + 1], y0[1] - r.x[3 * (N - 1) + 1],
    cpu.tension[N - 2] / cpu.tension[0], r.tension[N - 2] / r.tension[0], cpu.peak, Math.max(...r.tension)];
  const v = poleRes[`${key}_${ratio}`];
  log(`${key} pole, weights ${ratio} : 1, 1.5 turns on a 10 cm vertical pole (mu 0.2, holds below 6.59): heavy weight drop in 2 s ` +
    `CPU ${(v[0] * 1e3).toFixed(1)} mm, GPU ${(v[1] * 1e3).toFixed(1)} mm; leg tension ratio CPU ${v[2].toFixed(2)}, GPU ${v[3].toFixed(2)}; ` +
    `largest tension CPU ${v[4].toFixed(0)} (peak), GPU ${v[5].toFixed(0)} N (now)`);
  g.destroy();
}
result.pole = poleRes;

// the rope against itself (Chain.selfContacts, tools/self_test.ts): a 2 m rope let go upright falls
// into a heap. A heap is chaotic, so the two chains end in different ones; compared are the
// nearest approach of the rope to itself (in units of the gap, 1: they touch; over the frames), and
// how many parts touch at the end. Without the contact the rope lies in itself (nearest ~0).
const selfRes: Record<string, number[]> = {};
for (const [key, gapF] of [['nylon_learned', 1], ['nylon_learned', 2], ['shockcord_learned', 1], ['nylon_learned', 0]] as const) {
  const mat = mats.find((m) => m.key === key)!;
  const N = 81, gap = (gapF || 1) * mat.diameter;
  const mk = () => {
    const c = new Chain(mat, Array.from({ length: N }, (_, i) => {
      const u = i / (N - 1), th = 2 * Math.PI * u;
      return [0.02 * Math.sin(3 * th), 0.05 + 2 * (1 - u), 0.02 * Math.cos(2 * th)];
    }), 3);
    c.selfGap = gapF * mat.diameter;
    return c;
  };
  const cpu = mk(), skip = Math.max(2, cpu.selfSkip()), o = [0, 0, 0, 0, 0];
  const g = new ChainGPU(device, gpu, mk(), model.nets[ROPE[key]], { ropes: 1, netKey: ROPE[key], family: model.index.families.indexOf(ROPE[key]) });
  const near = (x: ArrayLike<number>) => {
    let d = Infinity, touch = 0;
    for (let i = 0; i < N - 1; i++) for (let j = i + skip; j < N - 1; j++) {
      closest(x, 3 * i, 3 * j, o);
      const q = Math.hypot(o[2], o[3], o[4]) / gap;
      d = Math.min(d, q); if (q < 1.1) touch++;
    }
    return [d, touch];
  };
  const lo = [Infinity, Infinity], n = [0, 0];
  for (let s = 0; s < 180; s++) {
    cpu.step(1 / 60); g.step(1 / 60);
    const r = await g.read();
    for (const [q, x] of [[0, cpu.x], [1, r.x]] as const) { const [d, c] = near(x); lo[q] = Math.min(lo[q], d); n[q] = c; }
  }
  selfRes[`${key}_${gapF}`] = [...lo, ...n];
  log(`${key} falling into a heap, ${gapF ? `keeps ${gapF} d from itself` : 'no self-contact'}: nearest CPU ${lo[0].toFixed(2)}, GPU ${lo[1].toFixed(2)} of the gap; parts touching at the end ${n[0]} / ${n[1]}`);
  g.destroy();
}
result.self = selfRes;

// does a rope come to rest (tools/rest_test.ts): wound 2.5 turns round a pole by its free end, let go
// and left for 5 s; the mean node speed over the 5th second (a coil that trembles by itself: 20-400
// mm/s; which way the slack coil falls is chaotic, so the two chains are not compared node by node)
const restRes: Record<string, number[]> = {};
for (const key of ['nylon_learned', 'polyester_learned', 'steel_learned', 'shockcord_learned']) {
  const mat = mats.find((m) => m.key === key)!, h = 1 / 60, N = 81, TURNS = 2.5, WIND = 3.75;
  const mk = () => {
    const c = new Chain(mat, Array.from({ length: N }, (_, i) => [-1 + i * 3 / (N - 1), mat.diameter / 2 + 0.002, 0.25]), 1);
    c.addBar({ x: 0, y: 0, r: 0.05, z0: 0, z1: 1.2, mu: 0.25, vertical: true });
    c.pin(0);
    c.selfGap = 2 * Math.max(mat.diameter, 0.006);
    return c;
  };
  const cpu = mk();
  const g = new ChainGPU(device, gpu, mk(), model.nets[ROPE[key]], { ropes: 1, netKey: ROPE[key], family: model.index.families.indexOf(ROPE[key]) });
  cpu.grab(N - 1);
  const x0 = [...cpu.heldTarget], a0 = Math.atan2(x0[2], x0[0]), r0 = Math.hypot(x0[0], x0[2]);
  g.hold(N - 1, x0, true);
  const go = Math.round(WIND / h), end = go + 300, last: ArrayLike<number>[] = [], mean = [0, 0];
  for (let s = 0; s < end; s++) {
    if (s < go) {
      const t = s * h, a = a0 + 2 * Math.PI * TURNS * t / WIND, r = 0.45 + (1 - Math.min(t / 1.5, 1)) * (r0 - 0.45);
      const q = [r * Math.cos(a), x0[1] + (0.5 - x0[1]) * Math.min(t / 0.5, 1), r * Math.sin(a)];
      cpu.heldTarget = q; g.hold(N - 1, q);
    } else if (s === go) { cpu.release(); g.hold(-1, x0); }
    cpu.step(h); g.step(h);
    if (s < end - 61) continue;
    const now = [Float64Array.from(cpu.x), (await g.read()).x];
    if (last.length) for (const q of [0, 1]) for (let i = 1; i < N; i++) {
      mean[q] += Math.hypot(now[q][3 * i] - last[q][3 * i], now[q][3 * i + 1] - last[q][3 * i + 1], now[q][3 * i + 2] - last[q][3 * i + 2]) / h / 60 / (N - 1);
    }
    last[0] = now[0]; last[1] = now[1];
  }
  restRes[key] = mean;
  log(`${key} wound 2.5 turns round a pole and let go: mean node speed after 4-5 s CPU ${(mean[0] * 1e3).toFixed(1)}, GPU ${(mean[1] * 1e3).toFixed(1)} mm/s`);
  g.destroy();
}
result.rest = restRes;

// speed: many ropes, one step of 1/60 s with the chain's substeps (24)
const perf: Record<number, number> = {};
const nylon = mats.find((m) => m.key === 'nylon_learned')!;
for (const R of [1, 64, 1024]) {
  const g = new ChainGPU(device, gpu, dropChain(nylon, 80, 1.3, 2.6), model.nets.rope3, { ropes: R, netKey: 'rope3', family: 0 });
  for (let s = 0; s < 3; s++) g.step(1 / 60);
  await device.queue.onSubmittedWorkDone();
  const t0 = performance.now();
  for (let s = 0; s < 30; s++) g.step(1 / 60);
  await device.queue.onSubmittedWorkDone();
  perf[R] = (performance.now() - t0) / 30;
  log(`${R} ropes x 81 nodes, 1/60 s (24 substeps): ${perf[R].toFixed(2)} ms`);
  g.destroy();
}
result.perf = perf;
(window as unknown as { gpuCheck: unknown }).gpuCheck = result;
log('tamam');
