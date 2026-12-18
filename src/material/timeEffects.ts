// Rope-level rate and creep terms on top of the rate-independent learned material, as in
// ml/rope_sim/time_effects.py (same constants and formulas; sources there and in docs/notes.md,
// "Rate and creep as rope-level terms"). Inertia is not here: the solver has the masses.

const LN10 = Math.log(10);
export const REF_STRAIN_RATE = 1e-3;   // 1/s, about a datasheet tensile test
const CREEP_T0 = 1.0;                  // s

export interface TimeEffects {
  rateSlope: number;     // relative stiffness increase per decade of strain rate
  rateMax: number;       // cap of that increase (the largest one measured)
  creepLoad: number;     // creep strain per decade of time / (load / break load)
  creepStrain: number;   // creep strain per decade of time / current strain (rubber)
}

/** Force multiplier at fixed strain; 1 at or below the reference rate (and when unloading). */
export function stiffnessFactor(t: TimeEffects, strainRate: number) {
  if (strainRate <= REF_STRAIN_RATE || t.rateSlope === 0) return 1;
  return 1 + Math.min(t.rateSlope * Math.log10(strainRate / REF_STRAIN_RATE), t.rateMax);
}

/** Advance the creep strain by dt (strain-hardening form: exactly c log10(1 + t / t0) at a
 * constant load, no clock per segment, no recovery after unloading). */
export function creepStep(t: TimeEffects, creep: number, loadFraction: number, strain: number, dt: number) {
  const c = Math.max(t.creepLoad * loadFraction + t.creepStrain * strain, 0);
  if (c <= 1e-12) return creep;
  const a = LN10 / c, u = a * creep;
  if (u > 60) return creep;
  return Math.log(Math.exp(u) + dt / CREEP_T0) / a;
}

const NONE: TimeEffects = { rateSlope: 0, rateMax: 0, creepLoad: 0, creepStrain: 0 };

// by rope key of the demo materials (time_effects.py TIME_EFFECTS)
export const TIME_EFFECTS: Record<string, TimeEffects> = {
  nylon: { ...NONE, rateSlope: 0.07, rateMax: 0.24, creepLoad: 0.006 },
  polyester: { ...NONE, creepLoad: 0.0033 },
  steel: NONE,
  shockcord: { ...NONE, creepStrain: 0.015 },
};
