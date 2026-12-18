// Development check (gpu-check.html): the GPU network evaluator against the CPU one
// (src/material/ropeNet.ts, float64) on the exported test rows and on random inputs, and its
// speed. Results go to the page and to window.gpuCheck.
import { loadRopeModel } from '../src/material/ropeNet';
import { NET_OUT, RopeNetGPU } from '../src/gpu/ropeNetGPU';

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
(window as unknown as { gpuCheck: unknown }).gpuCheck = result;
log('tamam');
