// Rope-level tension laws for the interactive preview (classic physics, not the learned model).
// Each law gives tension (N) from axial strain on first loading, shaped after the calibrated
// products (docs/calibration.md, docs/shockcord_check.md). No hysteresis, plastic set, bending
// or rate effects yet: those come with the learned material model.
import type { TimeEffects } from '../../src/material/timeEffects';

export interface RopeMaterial {
  key: string;
  label: string;
  diameter: number;   // m
  mu: number;         // kg/m
  mbl: number;        // N, rope break load (the weakest-link draw is centred on it)
  weibullM: number;   // strength scatter along the rope
  tension: (eps: number) => number;     // first loading
  // permanent set left after loading to epsMax: unloading and reloading below epsMax follow a
  // straight line from (setStrain, 0) to (epsMax, tension(epsMax)), so a first loading loses
  // energy (nylon ~45-60 %, docs/notes.md phase 1d) and a snapped rope recoils less
  setStrain: (epsMax: number) => number;
  // optional history-dependent law (learned model): tension from the strain, the largest strain
  // so far, the strain at the last load reversal and the load direction (+1 / -1)
  branch?: (eps: number, epsMax: number, epsRev: number, dir: number) => number;
  // optional per-segment cached evaluation of `branch` (same arguments), see learned.ts
  segmentLaw?: () => { force(eps: number, epsMax: number, epsRev: number, dir: number): number };
  // dead band for detecting load reversals (strain), default 2e-4
  reversalTol?: number;
  // largest strain the learned law was trained on (beyond it the HUD warns)
  trainedStrain?: number;
  warm?: () => boolean;         // makes a piece of the law's tables ahead of use; false: all made
  // known limitation shown in the HUD
  caveat?: string;
  // rope-level rate and creep terms (src/material/timeEffects.ts), used with the learned law
  time?: TimeEffects;
  // bend efficiency (break load over a pin / straight break load) at D/d = 1, 2, 4, ..., 64,
  // for a 180 deg wrap; see bendEfficiency
  bendEff?: number[];
  // bending moment (N m) against curvature x diameter, free bend at zero tension, first loading
  // (learned model): M[i] at kd = kdMax (i / (M.length - 1))^2; see bendMoment
  bendM?: { kdMax: number; M: number[] };
  // break load of a section with a share c of the fibres cut (load-weighted, as the fibre-level
  // cut tests), over the intact break load; undefined: no cut data
  cutEff?: (c: number) => number;
  cutLabel?: string;   // where cutEff comes from (shown in the panel)
}

// Cuts offered per rope (load-weighted fraction, from the fibre-level cut tests, docs/notes.md
// "Cut tests at the QS speed": its residual against it)
export const CUTS: Record<string, { c: number; label: string; ref: number }[]> = {
  nylon: [{ c: 0.049, label: '1 yarn (1 of 21)', ref: 1.025 }, { c: 0.15, label: '3 yarns of one strand', ref: 0.731 },
    { c: 0.334, label: 'a whole strand (1 of 3)', ref: 0.675 }],
  polyester: [{ c: 0.022, label: '1 cover bundle (1 of 8)', ref: 0.991 }, { c: 0.044, label: '2 cover bundles', ref: 0.977 },
    { c: 0.125, label: '1 core yarn (1 of 7)', ref: 0.899 }],
  steel: [{ c: 0.143, label: '1 outer wire', ref: 0.835 }, { c: 0.285, label: '2 adjacent outer wires', ref: 0.702 },
    { c: 0.428, label: '3 adjacent outer wires', ref: 0.528 }],
};

// classic rule for a cut: the uncut share of the fibres carries the load at the same strength
const netShare = (c: number) => Math.max(0, 1 - c);

/** Bending moment (N m) at curvature x diameter kd from a bendM table: interpolated, past its end
 *  continued at the last secant stiffness. */
export function bendMoment(t: { kdMax: number; M: ArrayLike<number> }, kd: number) {
  const n = t.M.length - 1;
  if (kd >= t.kdMax) return t.M[n] * kd / t.kdMax;
  const u = Math.sqrt(Math.max(kd, 0) / t.kdMax) * n;
  const i = Math.min(Math.floor(u), n - 1);
  const k0 = t.kdMax * (i / n) ** 2, k1 = t.kdMax * ((i + 1) / n) ** 2;
  return t.M[i] + (t.M[i + 1] - t.M[i]) * (kd - k0) / (k1 - k0);
}

// Bend efficiencies from the fibre-level reference (bend sweep with 5 seeds, docs/notes.md):
// D/d 1-8 measured, made non-decreasing (steel 0.66 / 0.64 / 0.59 is within the seed scatter of a
// flat run and pooled); D/d 16-64 continue to 1 with the shape of the published curves (fibre
// rope ~0.95 at 16, wire rope ~0.87 at 16 and ~0.95 at 32). Polyester: the sweep with the
// yarn that sets on first loading (2026-12-19, 0.70 / 0.74 / 0.82 / 0.97, +-0.04).
// The learned utilisation network was tried first (break where its largest fibre utilisation
// reaches a calibrated level): within ~0.03 of these for polyester and ~0.1 for nylon, but for
// steel it gives no loss at D/d 8, because the chain cannot give it the twist the strand takes
// on a pin (docs/notes.md, "Breaks over a bar").
const BEND_NYLON = [0.41, 0.62, 0.77, 0.91, 0.95, 0.98, 1];
const BEND_POLYESTER = [0.70, 0.74, 0.82, 0.97, 0.98, 0.99, 1];
const BEND_STEEL = [0.63, 0.63, 0.63, 0.75, 0.87, 0.95, 1];

/** Strength factor of a rope bent over a pin of diameter D (Dd = D / d) through the wrap angle
 *  `wrap` (rad): the table value, log-interpolated in D/d, with the loss scaled by the wrap up to
 *  the reference's 180 deg (an assumption: the reference only has 180 deg wraps). */
export function bendEfficiency(tab: number[], Dd: number, wrap: number) {
  const u = Math.min(Math.max(Math.log2(Math.max(Dd, 1e-6)), 0), tab.length - 1);
  const i = Math.min(Math.floor(u), tab.length - 2), f = u - i;
  const e = tab[i] + (tab[i + 1] - tab[i]) * f;
  return 1 - (1 - e) * Math.min(1, Math.max(wrap, 0) / Math.PI);
}

const softplus = (x: number) => (x > 30 ? x : Math.log1p(Math.exp(x)));
const STEEL_EA = 3.0e6, STEEL_TY = 0.9 * 22000;
const steelT = (e: number) => {
  const ey = STEEL_TY / STEEL_EA;
  return e <= ey ? STEEL_EA * Math.max(e, 0) : STEEL_TY + 0.03 * STEEL_EA * (e - ey);
};

export const MATERIALS: RopeMaterial[] = [
  {
    // 6 mm 3-strand nylon (Marlow 8.3 kN, ~20 % at 50 % of break; sim: 18 % at 50 %, 29 % at break)
    key: 'nylon', label: '6 mm 3-strand nylon', diameter: 6e-3, mu: 0.023, mbl: 8340, weibullM: 15,
    tension: (e) => 8340 * Math.pow(Math.max(e, 0) / 0.29, 1.5),
    // fiber sim, 0.4 -> 20 % MBL: ~9.5 % first range, ~5.6 % residual right after unloading
    setStrain: (em) => 0.55 * em,
    bendEff: BEND_NYLON,
    cutEff: netShare, cutLabel: 'share of uncut fibres',
  },
  {
    // 8 mm polyester 8-plait (Marlow): 8.7 kN, 1.7 % at 10 %, 2.8 % at 20 %, 13 % at break
    key: 'polyester', label: '8 mm braided polyester', diameter: 8e-3, mu: 0.040, mbl: 8700, weibullM: 15,
    tension: (e) => 8700 * Math.pow(Math.max(e, 0) / 0.13, 1.05),
    setStrain: (em) => 0.3 * em,   // assumed (no cyclic data for polyester yet)
    bendEff: BEND_POLYESTER,
    cutEff: netShare, cutLabel: 'share of uncut fibres',
  },
  {
    // 5 mm 1x7 steel guy strand (CSA G12 grade 1500): EA ~3.0 MN, yield ~0.9 MBL, ~22 kN
    key: 'steel', label: '5 mm steel strand (1x7)', diameter: 5e-3, mu: 0.130, mbl: 22000, weibullM: 25,
    tension: steelT,
    // elastic unloading with the initial stiffness: set only after yielding
    setStrain: (em) => Math.max(0, em - steelT(em) / STEEL_EA),
    bendEff: BEND_STEEL,
    cutEff: netShare, cutLabel: 'share of uncut fibres',
  },
  {
    // 8 mm shock cord (Marlow 48-70 N at 100 %, sim 54 N); the braided cover locks up past
    // ~150 % and the cord breaks near 3.2 kN at ~240 % (fiber-level sim, docs/shockcord_check.md)
    key: 'shockcord', label: '8 mm shock cord', diameter: 8e-3, mu: 0.048, mbl: 3200, weibullM: 8,
    tension: (e) => {
      const x = Math.max(e, 0);
      return 54 * x + 3425 * 0.1 * (softplus((x - 1.5) / 0.1) - softplus(-1.5 / 0.1));
    },
    setStrain: (em) => 0.1 * em,   // rubber is mostly elastic; ~15 % loop loss (provisional)
  },
];

// Lanczos approximation of the gamma function (for the Weibull mean)
export function gamma(z: number): number {
  const g = 7;
  const c = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
    -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
    1.5056327351493116e-7];
  if (z < 0.5) return Math.PI / (Math.sin(Math.PI * z) * gamma(1 - z));
  z -= 1;
  let x = c[0];
  for (let i = 1; i < g + 2; i++) x += c[i] / (z + i);
  const t = z + g + 0.5;
  return Math.sqrt(2 * Math.PI) * Math.pow(t, z + 0.5) * Math.exp(-t) * x;
}

export function mulberry32(seed: number) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
