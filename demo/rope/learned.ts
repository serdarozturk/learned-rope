// Pilot learned rope material (phase 2-pilot, ml/scripts/pilot_train.py): one small network
// for all four ropes, trained on slab forces of the fiber-level simulation. Axial behaviour
// only: force from the current strain and the loading history (largest strain so far, strain
// at the last load reversal, load direction). Monotone in the current strain by construction.
// A throw-away prototype to test the data -> training -> browser chain, not the final model.
import model from './pilot_model.json';
import { MATERIALS, RopeMaterial } from './materials';

interface PilotModel {
  families: string[];
  strain_scale: Record<string, number>;
  ref_mbl: Record<string, number>;
  layers: { W: number[][]; b: number[] }[];   // SiLU MLP, input [eps, context...]
}

const M = model as unknown as PilotModel;
const LAYERS = M.layers.map((l) => ({ W: l.W.map((r) => Float64Array.from(r)), b: Float64Array.from(l.b) }));
const WIDTH = Math.max(...LAYERS.map((l) => l.b.length), LAYERS[0].W[0].length);
let bufA = new Float64Array(WIDTH), bufB = new Float64Array(WIDTH);
const silu = (v: number) => v / (1 + Math.exp(-v));

function mlp(input: Float64Array): number {
  let h = bufA, out = bufB;
  h.set(input);
  let n = input.length;
  for (let li = 0; li < LAYERS.length; li++) {
    const { W, b } = LAYERS[li];
    for (let j = 0; j < b.length; j++) {
      const wr = W[j];
      let a = b[j];
      for (let i = 0; i < n; i++) a += wr[i] * h[i];
      out[j] = li < LAYERS.length - 1 ? silu(a) : a;
    }
    n = b.length;
    const t = h; h = out; out = t;
  }
  bufA = h; bufB = out;
  return h[0];
}

// demo material key -> training family
const FAMILY: Record<string, string> = { nylon: 'rope3', polyester: 'braid', steel: 'steel', shockcord: 'elastic' };

function makeForce(fam: string) {
  const s = M.strain_scale[fam];
  const mbl = M.ref_mbl[fam];
  const fi = M.families.indexOf(fam);
  // input: eps/s, eps_max/s, eps_rev/s, direction, one-hot family, rate (0)
  const x = new Float64Array(LAYERS[0].W[0].length);
  const raw = (e: number, em: number, er: number, dir: number) => {
    const clip = (v: number) => Math.min(v / s, 1.2);
    x.fill(0);
    x[0] = clip(e); x[1] = clip(em); x[2] = clip(er); x[3] = dir; x[4 + fi] = 1;
    return mlp(x) * mbl;
  };
  // Beyond the trained range (about the strain at break) continue linearly, at least half the
  // break load per strain scale, so overloaded segments still stiffen until they break.
  const eHi = s;
  const kMin = 0.5 * mbl / s;
  return (e: number, em: number, er: number, dir: number) => {
    if (e <= eHi) return Math.max(0, raw(e, em, er, dir));
    const f = raw(eHi, Math.min(em, eHi), er, dir);
    const k = Math.max(kMin, (f - raw(0.98 * eHi, Math.min(em, eHi), er, dir)) / (0.02 * eHi));
    return Math.max(0, f + k * (e - eHi));
  };
}

function learned(base: RopeMaterial): RopeMaterial {
  const fam = FAMILY[base.key];
  const force = makeForce(fam);
  // permanent set: where the unloading branch from em reaches zero force. Needed every time a
  // segment reaches a new maximum strain, so tabulated once (65 points up to 1.2 x the strain
  // scale) and interpolated: 25 network calls per update made a frame take ~0.5 s.
  const sMax = 1.2 * M.strain_scale[fam], NT = 64;
  const setTab = new Float64Array(NT + 1);
  for (let i = 1; i <= NT; i++) {
    const em = (sMax * i) / NT;
    let lo = 0, hi = em;
    if (force(0, em, em, -1) <= 0) {
      for (let it = 0; it < 20; it++) {
        const mid = (lo + hi) / 2;
        if (force(mid, em, em, -1) > 0) hi = mid; else lo = mid;
      }
    }
    setTab[i] = lo;
  }
  return {
    ...base,
    key: base.key + '_learned',
    label: base.label + ' · öğrenilmiş (deneme)',
    tension: (e) => force(e, Math.max(e, 0), 0, 1),
    setStrain: (em) => {
      const u = Math.min(Math.max(em, 0) / sMax, 1) * NT;
      const i = Math.min(Math.floor(u), NT - 1), f = u - i;
      return setTab[i] + (setTab[i + 1] - setTab[i]) * f;
    },
    branch: force,
  };
}

export const LEARNED_MATERIALS: RopeMaterial[] = MATERIALS.map(learned);
