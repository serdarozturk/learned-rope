// Pilot learned rope material (phase 2-pilot, ml/scripts/pilot_train.py): one small network
// for all four ropes, trained on slab forces of the fiber-level simulation. Axial behaviour
// only: force from the current strain and the loading history (largest strain so far, strain
// at the last load reversal, load direction). Trained to be monotone in the current strain.
// A throw-away prototype to test the data -> training -> browser chain, not the final model.
import model from './pilot_model.json';
import { MATERIALS, RopeMaterial } from './materials';

interface PilotModel {
  families: string[];
  strain_scale: Record<string, number>;
  ref_mbl: Record<string, number>;
  layers: { W: number[][]; b: number[] }[];   // SiLU MLP, input [eps, context...]
  train_max_strain?: Record<string, number>;  // largest slab strain in the training data
}
let calls = 0, firstBuilds = 0, unloadBuilds = 0, directCalls = 0;

const M = model as unknown as PilotModel;
const LAYERS = M.layers.map((l) => ({ W: l.W.map((r) => Float64Array.from(r)), b: Float64Array.from(l.b) }));
const WIDTH = Math.max(...LAYERS.map((l) => l.b.length), LAYERS[0].W[0].length);
let bufA = new Float64Array(WIDTH), bufB = new Float64Array(WIDTH);
const silu = (v: number) => v / (1 + Math.exp(-v));

function mlp(input: Float64Array): number {
  calls++;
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

// known gaps of the pilot data (docs/notes.md, phase 2-pilot)
const CAVEATS: Record<string, string> = {
  rope3: 'deneme modeli: sadece eksenel davranış (bükülme, hız etkisi, hasar yok)',
  braid: 'deneme modeli: sadece eksenel davranış (bükülme, hız etkisi, hasar yok)',
  steel: 'deneme modeli: akma noktası yuvarlatılmış (bu bölgede hata ~%8 MBL)',
  elastic: 'deneme modeli: düşük yükte yükleme-boşaltma verisi yok, salınımda fazla sert',
};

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

// Event-driven evaluation. The network is ~100x dearer than a closed-form law, but at a fixed
// loading history the force is a 1D curve of the strain. So the network only runs when the
// history changes and fills a small table; every substep then interpolates it, as cheap as the
// classic law:
//  * first loading (strain at or above the largest so far): the curve depends only on the
//    strain at the last reversal; one 49-point table per rope and (quantized) reversal strain,
//    shared by all segments;
//  * unloading / reloading below the maximum: one 17-point table per segment, rebuilt when the
//    segment's history (maximum, reversal strain, direction) changes, i.e. at load reversals.
// Strains within a small band below the maximum use the first-loading table, so a segment
// creeping up its loading curve never rebuilds anything.
export interface SegmentLaw { force(eps: number, em: number, er: number, dir: number): number }

function makeLawFactory(force: (e: number, em: number, er: number, dir: number) => number, s: number,
  setStrain: (em: number) => number) {
  const NF = 48, eTop = 1.2 * s, NU = 16, band = 2e-3 * s, q = 64 / s;
  const first = new Map<number, Float64Array>();
  const firstCurve = (er: number) => {
    const key = Math.round(er * q);
    let t = first.get(key);
    if (!t) {
      if (first.size > 2048) first.clear();
      firstBuilds++;
      t = new Float64Array(NF + 1);
      for (let i = 0; i <= NF; i++) { const e = (eTop * i) / NF; t[i] = force(e, e, key / q, 1); }
      first.set(key, t);
    }
    return t;
  };
  const interp = (t: Float64Array, u: number) => {
    const i = Math.min(Math.max(Math.floor(u), 0), t.length - 2), f = u - i;
    return t[i] + (t[i + 1] - t[i]) * f;
  };
  return (): SegmentLaw => {
    const un = new Float64Array(NU + 1);
    let kEm = -1, kEr = -1, kDir = 0, lo = 0, span = 1;
    return {
      force(eps, em, er, dir) {
        if (eps <= 0) return 0;
        if (eps >= em - band) {
          if (eps > eTop) { directCalls++; return force(eps, eps, er, 1); }   // past the table (near break)
          return interp(firstCurve(er), (eps / eTop) * NF);
        }
        // history changed by more than the quantization: rebuild
        if (dir !== kDir || Math.abs(em - kEm) > band || Math.abs(er - kEr) * q > 1) {
          kEm = em; kEr = er; kDir = dir; unloadBuilds++;
          lo = Math.min(setStrain(em), em) * 0.98; span = Math.max(em - lo, 1e-9);
          for (let i = 0; i <= NU; i++) un[i] = force(lo + (span * i) / NU, em, er, dir);
        }
        if (eps <= lo) return 0;
        return Math.max(0, interp(un, ((eps - lo) / span) * NU));
      },
    };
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
  const setStrain = (em: number) => {
    const u = Math.min(Math.max(em, 0) / sMax, 1) * NT;
    const i = Math.min(Math.floor(u), NT - 1), f = u - i;
    return setTab[i] + (setTab[i + 1] - setTab[i]) * f;
  };
  return {
    ...base,
    key: base.key + '_learned',
    label: base.label + ' · öğrenilmiş (deneme)',
    tension: (e) => force(e, Math.max(e, 0), 0, 1),
    setStrain,
    branch: force,
    segmentLaw: makeLawFactory(force, M.strain_scale[fam], setStrain),
    // load reversals smaller than 0.5 % of the strain scale are vibration, not a new history
    reversalTol: 5e-3 * M.strain_scale[fam],
    trainedStrain: M.train_max_strain?.[fam],
    caveat: CAVEATS[fam],
  };
}

export const LEARNED_MATERIALS: RopeMaterial[] = MATERIALS.map(learned);
/** Network calls so far (for profiling). */
export const pilotStats = () => ({ calls, firstBuilds, unloadBuilds, directCalls });
