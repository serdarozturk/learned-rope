// Learned rope material on the GPU: the networks of src/material/ropeNet.ts (energy with its
// gradient by backprop, utilisation) in a WGSL compute kernel, for batches of inputs.
//
// One workgroup of 256 threads (one per hidden unit) evaluates B inputs of one rope, so every
// weight read is used B times. Thread j keeps its unit's pre-activations for the B inputs in
// registers and the layer activations / gradients go through one 256 x B shared array. With
// the inputs and results that is 1140 B bytes of workgroup storage: B = 14 within the WebGPU
// default of 16 KB, 16 when the device allows 32 KB. The weights are stored twice for the
// hidden layers: transposed (forward, unit j reads W[j][i] for consecutive j) and as exported
// (backward, unit i reads W[j][i] for consecutive i), so both passes read coalesced.
//
// Input per item: n_in floats, as RopeNet.setInput builds them (x, scaled context, one-hot).
// Output per item: g, dg/dx0, dg/dx1, dg/dx2, util max, util mean.

import type { LayerInfo, ModelIndex, RopeInfo } from '../material/ropeNet';

export const NET_OUT = 6;         // floats per output item
const BYTES_PER_B = (256 + 23 + 6) * 4;   // workgroup storage per batch item

interface RopeOffsets { energy: number[]; util: number[] }   // uniform words, see Meta below

/** Packs the weights of all ropes for the GPU kernel. */
function pack(index: ModelIndex, weights: Float32Array) {
  const parts: Float32Array[] = [];
  let n = 0;
  const put = (a: Float32Array) => { const o = n; parts.push(a); n += a.length; return o; };
  const transposed = (l: LayerInfo) => {
    const t = new Float32Array(l.rows * l.cols);
    for (let j = 0; j < l.rows; j++) for (let i = 0; i < l.cols; i++) t[i * l.rows + j] = weights[l.W + j * l.cols + i];
    return t;
  };
  const offsets: Record<string, RopeOffsets> = {};
  for (const [key, r] of Object.entries(index.ropes)) {
    check(key, r);
    const e = r.energy, u = r.util;
    const slice = (o: number, len: number) => weights.slice(o, o + len);
    // energy: per hidden layer WT, W, b; output layer W (as a row) and b
    const energy: number[] = [];
    for (let li = 0; li < 3; li++) {
      energy.push(put(transposed(e[li])), put(slice(e[li].W, e[li].rows * e[li].cols)), put(slice(e[li].b, e[li].rows)));
    }
    energy.push(put(slice(e[3].W, e[3].cols)), put(slice(e[3].b, 1)));
    const util: number[] = [];
    for (let li = 0; li < 3; li++) util.push(put(transposed(u[li])), put(slice(u[li].b, u[li].rows)));
    util.push(put(slice(u[3].W, u[3].rows * u[3].cols)), put(slice(u[3].b, u[3].rows)));
    offsets[key] = { energy, util };
  }
  const all = new Float32Array(n);
  let o = 0;
  for (const p of parts) { all.set(p, o); o += p.length; }
  return { all, offsets };
}

function check(key: string, r: RopeInfo) {
  const ok = r.hidden === 256 && r.n_in === 23 && r.n_x === 3 && r.energy.length === 4 && r.util.length === 4
    && r.energy[3].rows === 1 && r.util[3].rows === 2;
  if (!ok) throw new Error(`ropeNetGPU: ${key} has a layout the kernel was not written for`);
}

const wgsl = (NET_B: number) => /* wgsl */ `
const H = 256u;
const B = ${NET_B}u;
const NIN = 23u;
const NX = 3u;
const NOUT = ${NET_OUT}u;

// word offsets into w: energy (WT0 W0 b0 WT1 W1 b1 WT2 W2 b2 W3 b3), util (WT0 b0 WT1 b1 WT2 b2 W3 b3)
struct Meta {
  e: array<vec4u, 3>,     // 11 used
  u: array<vec4u, 2>,     // 8 used
  countAt: u32, first: u32, pad0: u32, pad1: u32,   // item count: cnt[countAt]
}

@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read> inp: array<f32>;
@group(0) @binding(2) var<storage, read_write> outp: array<f32>;
@group(0) @binding(3) var<uniform> m: Meta;
@group(0) @binding(4) var<storage, read> cnt: array<u32>;

var<workgroup> sh: array<f32, ${256 * NET_B}>;   // [b * H + unit]
var<workgroup> xin: array<f32, ${23 * NET_B}>;   // [b * NIN + i]
var<workgroup> red: array<f32, ${NET_B * 6}>;    // g [0, B), dg [B, 4B), util [4B, 6B)

fn eo(i: u32) -> u32 { return m.e[i / 4u][i % 4u]; }
fn uo(i: u32) -> u32 { return m.u[i / 4u][i % 4u]; }
fn sig(a: f32) -> f32 { return 1.0 / (1.0 + exp(-a)); }
fn silu(a: f32) -> f32 { return a * sig(a); }
fn dsilu(a: f32) -> f32 { let s = sig(a); return s * (1.0 + a * (1.0 - s)); }

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) j: u32) {
  let base = m.first + wg.x * B;
  let count = cnt[m.countAt];
  for (var t = j; t < NIN * B; t += H) {
    let item = base + t / NIN;
    xin[t] = select(0.0, inp[item * NIN + t % NIN], item < count);
  }
  workgroupBarrier();

  // ---- energy network, forward ----
  var z0: array<f32, ${NET_B}>;
  var z1: array<f32, ${NET_B}>;
  var z2: array<f32, ${NET_B}>;
  {
    let wt = eo(0u); let bb = w[eo(2u) + j];
    for (var b = 0u; b < B; b++) { z0[b] = bb; }
    for (var i = 0u; i < NIN; i++) {
      let wi = w[wt + i * H + j];
      for (var b = 0u; b < B; b++) { z0[b] += wi * xin[b * NIN + i]; }
    }
    for (var b = 0u; b < B; b++) { sh[b * H + j] = silu(z0[b]); }
  }
  workgroupBarrier();
  {
    let wt = eo(3u); let bb = w[eo(5u) + j];
    for (var b = 0u; b < B; b++) { z1[b] = bb; }
    for (var i = 0u; i < H; i++) {
      let wi = w[wt + i * H + j];
      for (var b = 0u; b < B; b++) { z1[b] += wi * sh[b * H + i]; }
    }
  }
  workgroupBarrier();
  for (var b = 0u; b < B; b++) { sh[b * H + j] = silu(z1[b]); }
  workgroupBarrier();
  {
    let wt = eo(6u); let bb = w[eo(8u) + j];
    for (var b = 0u; b < B; b++) { z2[b] = bb; }
    for (var i = 0u; i < H; i++) {
      let wi = w[wt + i * H + j];
      for (var b = 0u; b < B; b++) { z2[b] += wi * sh[b * H + i]; }
    }
  }
  workgroupBarrier();
  // output g = W3 . silu(z2) + b3: each thread its term, summed below
  let w3 = w[eo(9u) + j];
  for (var b = 0u; b < B; b++) { sh[b * H + j] = w3 * silu(z2[b]); }
  workgroupBarrier();
  if (j < B) {
    var s = w[eo(10u)];
    for (var i = 0u; i < H; i++) { s += sh[j * H + i]; }
    red[j] = s;
  }
  workgroupBarrier();

  // ---- backward: dg/d(input) ----
  for (var b = 0u; b < B; b++) { sh[b * H + j] = w3 * dsilu(z2[b]); }
  workgroupBarrier();
  var g: array<f32, ${NET_B}>;
  {
    let wf = eo(7u);   // W2 as exported: [unit j of layer 2][unit i of layer 1]
    for (var b = 0u; b < B; b++) { g[b] = 0.0; }
    for (var k = 0u; k < H; k++) {
      let wk = w[wf + k * H + j];
      for (var b = 0u; b < B; b++) { g[b] += wk * sh[b * H + k]; }
    }
  }
  workgroupBarrier();
  for (var b = 0u; b < B; b++) { sh[b * H + j] = g[b] * dsilu(z1[b]); }
  workgroupBarrier();
  {
    let wf = eo(4u);
    for (var b = 0u; b < B; b++) { g[b] = 0.0; }
    for (var k = 0u; k < H; k++) {
      let wk = w[wf + k * H + j];
      for (var b = 0u; b < B; b++) { g[b] += wk * sh[b * H + k]; }
    }
  }
  workgroupBarrier();
  for (var b = 0u; b < B; b++) { sh[b * H + j] = g[b] * dsilu(z0[b]); }
  workgroupBarrier();
  // dg/dx_k = sum over units of W0[unit][k] * grad[unit], k < NX: one thread per (b, k)
  if (j < B * NX) {
    let b = j / NX; let k = j % NX; let wf = eo(1u);
    var s = 0.0;
    for (var i = 0u; i < H; i++) { s += w[wf + i * NIN + k] * sh[b * H + i]; }
    red[B + j] = s;
  }
  workgroupBarrier();

  // ---- utilisation network, forward ----
  {
    let wt = uo(0u); let bb = w[uo(1u) + j];
    for (var b = 0u; b < B; b++) { z0[b] = bb; }
    for (var i = 0u; i < NIN; i++) {
      let wi = w[wt + i * H + j];
      for (var b = 0u; b < B; b++) { z0[b] += wi * xin[b * NIN + i]; }
    }
    for (var b = 0u; b < B; b++) { sh[b * H + j] = silu(z0[b]); }
  }
  workgroupBarrier();
  {
    let wt = uo(2u); let bb = w[uo(3u) + j];
    for (var b = 0u; b < B; b++) { z1[b] = bb; }
    for (var i = 0u; i < H; i++) {
      let wi = w[wt + i * H + j];
      for (var b = 0u; b < B; b++) { z1[b] += wi * sh[b * H + i]; }
    }
  }
  workgroupBarrier();
  for (var b = 0u; b < B; b++) { sh[b * H + j] = silu(z1[b]); }
  workgroupBarrier();
  {
    let wt = uo(4u); let bb = w[uo(5u) + j];
    for (var b = 0u; b < B; b++) { z2[b] = bb; }
    for (var i = 0u; i < H; i++) {
      let wi = w[wt + i * H + j];
      for (var b = 0u; b < B; b++) { z2[b] += wi * sh[b * H + i]; }
    }
  }
  workgroupBarrier();
  for (var b = 0u; b < B; b++) { sh[b * H + j] = silu(z2[b]); }
  workgroupBarrier();
  if (j < B * 2u) {
    let b = j / 2u; let r = j % 2u;
    var s = w[uo(7u) + r];
    let wr = uo(6u) + r * H;
    for (var i = 0u; i < H; i++) { s += w[wr + i] * sh[b * H + i]; }
    red[4u * B + j] = s;
  }
  workgroupBarrier();

  if (j < B) {
    let item = base + j;
    if (item < count) {
      let o = item * NOUT;
      outp[o] = red[j];
      outp[o + 1u] = red[B + j * NX];
      outp[o + 2u] = red[B + j * NX + 1u];
      outp[o + 3u] = red[B + j * NX + 2u];
      outp[o + 4u] = red[4u * B + j * 2u];
      outp[o + 5u] = red[4u * B + j * 2u + 1u];
    }
  }
}
`;

/** The four rope networks on one GPU device; evaluates batches of inputs of one rope. */
export class RopeNetGPU {
  readonly device: GPUDevice;
  readonly pipeline: GPUComputePipeline;
  readonly batch: number;   // inputs per workgroup
  private weights: GPUBuffer;
  private offsets: Record<string, RopeOffsets>;
  private metas = new Map<string, GPUBuffer>();
  private counts = new Map<number, GPUBuffer>();

  constructor(device: GPUDevice, index: ModelIndex, weights: Float32Array) {
    this.device = device;
    const { all, offsets } = pack(index, weights);
    this.offsets = offsets;
    this.weights = device.createBuffer({ size: all.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(this.weights, 0, all);
    this.batch = Math.min(16, Math.floor(device.limits.maxComputeWorkgroupStorageSize / BYTES_PER_B));
    const module = device.createShaderModule({ code: wgsl(this.batch) });
    this.pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  }

  /** Uniform block for one rope (cached per rope / count word / first item). */
  private meta(key: string, countAt: number, first: number) {
    const id = `${key}|${countAt}|${first}`;
    let buf = this.metas.get(id);
    if (!buf) {
      const o = this.offsets[key];
      if (!o) throw new Error(`ropeNetGPU: unknown rope ${key}`);
      const u = new Uint32Array(24);
      o.energy.forEach((v, i) => { u[i] = v; });
      o.util.forEach((v, i) => { u[12 + i] = v; });
      u[20] = countAt; u[21] = first;
      buf = this.device.createBuffer({ size: u.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(buf, 0, u);
      this.metas.set(id, buf);
    }
    return buf;
  }

  private countBuffer(count: number) {
    let buf = this.counts.get(count);
    if (!buf) {
      buf = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(buf, 0, new Uint32Array([count, 0, 0, 0]));
      this.counts.set(count, buf);
    }
    return buf;
  }

  /** A bind group for encode(): evaluates the items of `input` (23 floats each) into `output`
   *  (NET_OUT floats each) for rope `key`. The item count is a number, or the u32 at word
   *  `countAt` of a storage buffer written on the GPU (then dispatch with encodeIndirect). */
  bind(key: string, input: GPUBuffer, output: GPUBuffer, count: number | { buffer: GPUBuffer; countAt: number }, first = 0) {
    const cnt = typeof count === 'number' ? { buffer: this.countBuffer(count), countAt: 0 } : count;
    return this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.weights } },
        { binding: 1, resource: { buffer: input } },
        { binding: 2, resource: { buffer: output } },
        { binding: 3, resource: { buffer: this.meta(key, cnt.countAt, first) } },
        { binding: 4, resource: { buffer: cnt.buffer } },
      ],
    });
  }

  /** Records the evaluation of items first..count-1 (a fixed count). */
  encode(pass: GPUComputePassEncoder, key: string, input: GPUBuffer, output: GPUBuffer, count: number, first = 0) {
    if (count <= first) return;
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bind(key, input, output, count, first));
    pass.dispatchWorkgroups(Math.ceil((count - first) / this.batch));
  }

  /** Records an evaluation whose workgroup count (ceil(count / batch)) is in `indirect`. */
  encodeIndirect(pass: GPUComputePassEncoder, bind: GPUBindGroup, indirect: GPUBuffer, offset: number) {
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, bind);
    pass.dispatchWorkgroupsIndirect(indirect, offset);
  }
}
