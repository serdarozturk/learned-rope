// Learned rope material (phase 3, ml/scripts/train.py): one energy network and one utilisation
// network per rope, exported by ml/scripts/export_model.py to public/model/.
//
// Inputs, as in training (all nondimensional):
//   x = (eps / ref, kd / k_ref, twd / t_ref)       strain, curvature x d, twist x d
//   c = context columns (index.context: value / scale), family one-hot, reserved (rate) zeros
// Outputs:
//   g (energy), dg/dx: N / mbl = dg/dx0, M / (mbl d) = m_scale dg/dx1, Q / (mbl d) = q_scale dg/dx2
//   util: (largest fiber utilisation, mean fiber utilisation)

export interface LayerInfo { rows: number; cols: number; W: number; b: number }

export interface RopeInfo {
  mbl: number; d: number; ref: number; k_ref: number; t_ref: number; m_scale: number; q_scale: number;
  hidden: number; n_x: number; n_in: number;
  energy: LayerInfo[]; util: LayerInfo[];
  set_table: { step: number; values: number[] };   // set / ref against eps_max / ref
  cut_table?: number[];                              // break load ratio with 0 .. 1/2 of the fibres cut, evenly spaced
  eps_train_max: number;                             // largest training strain (99.9th percentile)
  test: { x: number[]; c: number[]; g: number; dg: number[]; util: number[] }[];
}

export interface ModelIndex {
  format: number; activation: 'silu'; families: string[]; n_reserved: number;
  context: { name: string; scale: number | 'ref' | 'k_ref' | 't_ref' }[];
  ropes: Record<string, RopeInfo>; n_floats: number;
}

interface Layer { rows: number; cols: number; W: Float64Array; b: Float64Array }

const sigmoid = (a: number) => 1 / (1 + Math.exp(-a));

function layers(info: LayerInfo[], w: Float32Array): Layer[] {
  return info.map((l) => ({
    rows: l.rows, cols: l.cols,
    W: Float64Array.from(w.subarray(l.W, l.W + l.rows * l.cols)),
    b: Float64Array.from(w.subarray(l.b, l.b + l.rows)),
  }));
}

/** One rope's networks, evaluated on the CPU in float64. */
export class RopeNet {
  readonly info: RopeInfo;
  readonly family: number;
  readonly nCtx: number;
  private E: Layer[]; private U: Layer[];
  private pre: Float64Array[]; private act: Float64Array[]; private uAct: Float64Array[];
  private grad: Float64Array; private grad2: Float64Array;
  private input: Float64Array;

  readonly key: string;
  readonly index: ModelIndex;

  constructor(key: string, index: ModelIndex, weights: Float32Array) {
    this.key = key;
    this.index = index;
    this.info = index.ropes[key];
    this.family = index.families.indexOf(key);
    this.nCtx = index.context.length;
    this.E = layers(this.info.energy, weights);
    this.U = layers(this.info.util, weights);
    const width = Math.max(this.info.n_in, ...this.E.map((l) => l.rows));
    this.pre = this.E.map((l) => new Float64Array(l.rows));
    this.act = this.E.map((l) => new Float64Array(l.rows));
    this.uAct = this.U.map((l) => new Float64Array(l.rows));
    this.grad = new Float64Array(width); this.grad2 = new Float64Array(width);
    this.input = new Float64Array(this.info.n_in);
  }

  /** Network input from x (n_x values) and the scaled context columns (nCtx values). */
  setInput(x: ArrayLike<number>, ctx: ArrayLike<number>) {
    const inp = this.input, nx = this.info.n_x;
    inp.fill(0);
    for (let i = 0; i < nx; i++) inp[i] = x[i];
    for (let i = 0; i < this.nCtx; i++) inp[nx + i] = ctx[i];
    inp[nx + this.nCtx + this.family] = 1;
    return inp;
  }

  /** Energy g and its derivatives dg/dx (written to dg) for the input of the last setInput. */
  energyGrad(dg: Float64Array): number {
    const L = this.E, inp = this.input;
    // forward, keeping pre-activations
    let h: Float64Array = inp;
    for (let li = 0; li < L.length; li++) {
      const { rows, cols, W, b } = L[li];
      const z = this.pre[li], a = this.act[li];
      for (let j = 0; j < rows; j++) {
        let s = b[j];
        const o = j * cols;
        for (let i = 0; i < cols; i++) s += W[o + i] * h[i];
        z[j] = s;
        a[j] = li < L.length - 1 ? s * sigmoid(s) : s;
      }
      h = a;
    }
    const g = h[0];
    // backward: d g / d input
    let gIn = this.grad, gOut = this.grad2;
    gIn[0] = 1;
    for (let li = L.length - 1; li >= 0; li--) {
      const { rows, cols, W } = L[li];
      if (li < L.length - 1) {   // through the SiLU of this layer's output
        const z = this.pre[li];
        for (let j = 0; j < rows; j++) { const s = sigmoid(z[j]); gIn[j] *= s * (1 + z[j] * (1 - s)); }
      }
      gOut.fill(0, 0, cols);
      for (let j = 0; j < rows; j++) {
        const gj = gIn[j];
        if (gj === 0) continue;
        const o = j * cols;
        for (let i = 0; i < cols; i++) gOut[i] += W[o + i] * gj;
      }
      const t = gIn; gIn = gOut; gOut = t;
    }
    for (let i = 0; i < this.info.n_x; i++) dg[i] = gIn[i];
    return g;
  }

  /** Set (mean fiber rest strain) after a largest strain of epsMax, pure tension (export table). */
  setFromMax(epsMax: number) {
    const { ref, set_table: t } = this.info;
    const u = Math.max(epsMax, 0) / ref / t.step, v = t.values, n = v.length;
    if (u >= n - 1) {   // past the table: continue the last slope
      return ref * (v[n - 1] + (v[n - 1] - v[n - 2]) * (u - (n - 1)));
    }
    const i = Math.floor(u), f = u - i;
    return ref * (v[i] + (v[i + 1] - v[i]) * f);
  }

  /** Fiber utilisation (largest, mean) for the input of the last setInput. */
  util(out: Float64Array) {
    let h: Float64Array = this.input;
    const L = this.U;
    for (let li = 0; li < L.length; li++) {
      const { rows, cols, W, b } = L[li];
      const last = li === L.length - 1;
      const a = last ? out : this.uAct[li];
      for (let j = 0; j < rows; j++) {
        let s = b[j];
        const o = j * cols;
        for (let i = 0; i < cols; i++) s += W[o + i] * h[i];
        a[j] = last ? s : s * sigmoid(s);
      }
      h = a;
    }
    return out;
  }
}

export interface RopeModel { index: ModelIndex; nets: Record<string, RopeNet>; weights: Float32Array }

/** Load public/model/index.json and weights.bin. `read` defaults to fetch() (browser). */
export async function loadRopeModel(base = '/model/',
  read?: (name: string) => Promise<ArrayBuffer>): Promise<RopeModel> {
  const get = read ?? (async (name: string) => (await fetch(base + name)).arrayBuffer());
  const index = JSON.parse(new TextDecoder().decode(await get('index.json'))) as ModelIndex;
  const weights = new Float32Array(await get('weights.bin'));
  if (weights.length !== index.n_floats) throw new Error(`weights.bin: ${weights.length} floats, index says ${index.n_floats}`);
  const nets: Record<string, RopeNet> = {};
  for (const key of Object.keys(index.ropes)) nets[key] = new RopeNet(key, index, weights);
  return { index, nets, weights };
}
