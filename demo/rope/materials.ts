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
  // known limitation shown in the HUD
  caveat?: string;
  // rope-level rate and creep terms (src/material/timeEffects.ts), used with the learned law
  time?: TimeEffects;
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
    key: 'nylon', label: '6 mm 3 kollu naylon', diameter: 6e-3, mu: 0.023, mbl: 8340, weibullM: 15,
    tension: (e) => 8340 * Math.pow(Math.max(e, 0) / 0.29, 1.5),
    // fiber sim, 0.4 -> 20 % MBL: ~9.5 % first range, ~5.6 % residual right after unloading
    setStrain: (em) => 0.55 * em,
  },
  {
    // 8 mm polyester 8-plait (Marlow): 8.7 kN, 1.7 % at 10 %, 2.8 % at 20 %, 13 % at break
    key: 'polyester', label: '8 mm örgü polyester', diameter: 8e-3, mu: 0.040, mbl: 8700, weibullM: 15,
    tension: (e) => 8700 * Math.pow(Math.max(e, 0) / 0.13, 1.05),
    setStrain: (em) => 0.3 * em,   // assumed (no cyclic data for polyester yet)
  },
  {
    // 5 mm 1x7 steel guy strand (CSA G12 grade 1500): EA ~3.0 MN, yield ~0.9 MBL, ~22 kN
    key: 'steel', label: '5 mm çelik halat (1x7)', diameter: 5e-3, mu: 0.130, mbl: 22000, weibullM: 25,
    tension: steelT,
    // elastic unloading with the initial stiffness: set only after yielding
    setStrain: (em) => Math.max(0, em - steelT(em) / STEEL_EA),
  },
  {
    // 8 mm shock cord (Marlow 48-70 N at 100 %, sim 54 N); the braided cover locks up past
    // ~150 % and the cord breaks near 3.2 kN at ~240 % (fiber-level sim, docs/shockcord_check.md)
    key: 'shockcord', label: '8 mm bungee (şok kordonu)', diameter: 8e-3, mu: 0.048, mbl: 3200, weibullM: 8,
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
