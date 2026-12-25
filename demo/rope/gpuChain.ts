// The interactive preview's chain on the GPU (src/gpu/chainGPU.ts): the same fields and calls as
// demo/rope/chain.ts that demo/interactive.ts uses, backed by one GPU rope. The state comes back
// by an asynchronous readback, so what is drawn and shown is one or two frames old; the
// simulation itself never waits for it.
import { Chain } from './chain';
import { CHAIN_MAX_NODES, ChainGPU, MAX_PARTS, prepareChainGPU } from '../../src/gpu/chainGPU';
import { RopeNetGPU } from '../../src/gpu/ropeNetGPU';
import { loadRopeModel, type RopeModel } from '../../src/material/ropeNet';

export const ROPE: Record<string, string> = { nylon: 'rope3', polyester: 'braid', steel: 'steel', shockcord: 'elastic' };

export interface GpuContext { device: GPUDevice; net: RopeNetGPU; model: RopeModel; ready: Promise<void> }   // ready: the chain's programs are compiled

/** A WebGPU device that allows the chain kernel's workgroup storage, and the networks on it;
 *  null when WebGPU or the limit is not there (the CPU chain is used then). */
export async function initGpu(): Promise<GpuContext | null> {
  try {
    const adapter = await navigator.gpu?.requestAdapter();
    // the chain kernel keeps 24.6 kB per rope in workgroup memory (src/gpu/chainGPU.ts)
    if (!adapter || adapter.limits.maxComputeWorkgroupStorageSize < 28672) return null;
    // (timestamp-query: the wall scene shows the time the ropes take; not every browser has it)
    const requiredFeatures: GPUFeatureName[] = adapter.features.has('timestamp-query') ? ['timestamp-query'] : [];
    const device = await adapter.requestDevice({ requiredFeatures, requiredLimits: { maxComputeWorkgroupStorageSize: Math.min(32768, adapter.limits.maxComputeWorkgroupStorageSize) } });
    const model = await loadRopeModel(import.meta.env.BASE_URL + 'model/');
    const net = new RopeNetGPU(device, model.index, model.weights);
    return { device, net, model, ready: prepareChainGPU(device, net).catch(() => { /* the first chain compiles them, and says what is wrong */ }) };
  } catch (e) {
    console.warn('GPU chain unavailable, using the CPU chain:', e);
    return null;
  }
}

export class GpuChain {
  private gpu: ChainGPU | null = null;   // made at the first step, from the CPU chain as it then is
  private group: GpuChain[] = [this];    // the ropes this one can touch: one workgroup, stepped by the first
  private part = 0;
  readonly cpu: Chain;   // set-up data (pins, radii, strengths, bars) and the mirrored state
  readonly n: number;
  readonly onGpu = true;
  peak = 0;
  brokeAt = -1;
  private pending = false;
  private since = 0;
  /** Steps sent since the last state that came back was asked for: how far the graphics card is behind. */
  get waiting() { return this.group[0].pending ? this.group[0].since : 0; }
  private ctx: GpuContext;
  private net: string;

  constructor(ctx: GpuContext, cpu: Chain) {
    this.ctx = ctx;
    this.net = ROPE[cpu.mat.key.replace(/_learned$/, '')];
    this.cpu = cpu;
    this.n = cpu.n;
  }

  /** Lets these ropes touch each other, before their first step. False if they are too many. */
  static join(ropes: GpuChain[]) {
    if (ropes.length > MAX_PARTS || ropes.reduce((s, r) => s + r.n, 0) > CHAIN_MAX_NODES) return false;
    ropes.forEach((r, q) => { r.group = ropes; r.part = q; });
    return true;
  }

  /** Sets the ropes up on the graphics card now, not at the first step. */
  prepare() { if (this.part === 0 && !this.gpu) this.make(); }
  private make() {
    const { device, net, model } = this.ctx, g = this.group;
    const gpu = new ChainGPU(device, net, g.map((r) => r.cpu), g.map((r) => model.nets[r.net]), {
      ropes: 1, netKey: g.map((r) => r.net), family: g.map((r) => model.index.families.indexOf(r.net)),
    });
    for (const r of g) {
      r.gpu = gpu;
      if (r.cpu.held >= 0) gpu.hold(r.cpu.held, r.cpu.heldTarget, true, r.part);
      gpu.setObstacles(g.length > 1 ? [] : r.cpu.obstacles, r.part);
    }
    return gpu;
  }

  // the fields the preview reads, mirrored from the GPU
  get x() { return this.cpu.x; }
  get tension() { return this.cpu.tension; }
  get broken() { return this.cpu.broken; }
  get strength() { return this.cpu.strength; }
  get bendFactor() { return this.cpu.bendFactor; }
  get bars() { return this.cpu.bars; }
  get epsMax() { return this.cpu.epsMax; }
  get pinned() { return this.cpu.pinned; }
  get L0() { return this.cpu.L0; }
  get nodeR() { return this.cpu.nodeR; }
  get radius() { return this.cpu.radius; }
  get held() { return this.cpu.held; }
  get heldTarget() { return this.cpu.heldTarget; }
  set heldTarget(t: number[]) { this.cpu.heldTarget = t; this.gpu?.hold(this.cpu.held, t, false, this.part); }

  boxDrop(i: number) { return this.cpu.boxDrop(i); }
  get obstacles() { return this.cpu.obstacles; }
  // (ropes in one workgroup push each other's weights there, with their masses)
  set obstacles(ob: number[]) { this.cpu.obstacles = ob; if (this.group.length === 1) this.gpu?.setObstacles(ob, this.part); }
  hang(i: number, kg: number) {
    this.cpu.hang(i, kg);
    this.gpu?.setNode(i, this.cpu.mass[i], this.cpu.nodeR[i], !!this.cpu.pinned[i], this.part);
    this.gpu?.setBox(this.cpu.boxNode, this.part);
  }
  grab(i: number) { this.cpu.grab(i); this.gpu?.hold(i, this.cpu.heldTarget, true, this.part); }
  pin(i: number, on = true) {
    this.cpu.pin(i, on);
    this.gpu?.setNode(i, this.cpu.mass[i], this.cpu.nodeR[i], on, this.part);
  }
  get handMaxForce() { return this.cpu.handMaxForce; }
  /** Hand force (N), from the read-back position of the held node (a frame or two old). */
  handForce() {
    const i = this.cpu.held, t = this.cpu.heldTarget, x = this.cpu.x;
    if (i < 0) return 0;
    const d = Math.hypot(t[0] - x[3 * i], t[1] - x[3 * i + 1], t[2] - x[3 * i + 2]);
    return Math.min(this.cpu.handStiffness * d, this.cpu.handMaxForce);
  }
  release() { this.cpu.release(); this.gpu?.hold(-1, undefined, false, this.part); }
  ropeLength() { return this.cpu.ropeLength(); }
  /** Cuts a share c of the fibres of segment k (Chain.cutSegment). */
  cutSegment(k: number, c: number) {
    const eff = this.cpu.cutSegment(k, c);
    this.gpu?.setStrength(k, this.cpu.strength[k], this.part);
    return eff;
  }
  get cutAt() { return this.cpu.cutAt; }
  get cutFrac() { return this.cpu.cutFrac; }
  /** Puts the nodes at `points`, at rest, keeping the loading history (Chain.place). */
  place(points: number[][]) {
    this.cpu.place(points);
    this.gpu?.place(this.cpu.x, this.part);
    this.peak = 0;
    this.gen++;   // a readback in flight still has the old state
  }
  private gen = 0;

  /** One step of this rope and of those it is joined with: call it for each, the first one steps all. */
  step(dt: number) {
    if (this.part > 0) return;
    const gpu = this.gpu ?? this.make();
    gpu.step(dt);
    this.since++;
    if (this.pending) return;
    this.pending = true; this.since = 0;
    const gens = this.group.map((r) => r.gen);
    gpu.readAll().then((all) => {
      this.pending = false;
      this.group.forEach((r, q) => { if (gens[q] === r.gen) r.mirror(all[q]); });
    });
  }

  private mirror(r: Awaited<ReturnType<ChainGPU['read']>>) {
    this.cpu.x.set(r.x);
    this.cpu.tension.set(r.tension);
    this.cpu.bendFactor.set(r.bend);
    for (let k = 0; k < this.n - 1; k++) {
      this.cpu.epsMax[k] = r.seg(k)[1];
      if (r.broken[k] && !this.cpu.broken[k]) { this.cpu.broken[k] = 1; if (this.brokeAt < 0) this.brokeAt = k; }
    }
    this.peak = r.peak;
  }

  destroy() { if (this.part === 0) this.gpu?.destroy(); }
}
