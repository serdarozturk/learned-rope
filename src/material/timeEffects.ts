// Rope-level rate and creep terms on top of the rate-independent learned material, as in
// ml/rope_sim/time_effects.py (same constants and formulas; sources there and in docs/notes.md,
// "Rate and creep as rope-level terms"). Inertia is not here: the solver has the masses.

const LN10 = Math.log(10);
export const REF_STRAIN_RATE = 1e-3;   // 1/s, about a datasheet tensile test
const CREEP_T0 = 1.0;                  // s
// Shortest loading leg the mean strain rate is taken over. The solver's segment-scale jitter
// (a few ms, amplitude just above the reversal band) read as rates up to 0.2 /s and set a
// rate factor of 1.15 at a fixed strain: a settled 300 kg block on nylon was kicked back into
// a +-0.25 kN oscillation that never died (notes, open item 17). A drop catch takes ~150 ms.
export const RATE_T_MIN = 0.1;         // s
// The rate factor follows a higher target at once (a drop catch stiffens within its ~150 ms),
// a lower one only with this time constant. Following the leg-mean rate both ways, the factor
// swung within each cycle (up while loading, carried into unloading, down at the next leg) and
// a settled block was kicked back into an oscillation that never died: nylon 225 kg +-0.19 kN,
// 300 kg +-0.26 kN (open item 17). Held, it is nearly constant within a cycle: 225 kg settles to
// +-0.01 kN, 300 kg decays (+-0.08 kN after 15 s); 100 kg keeps +-0.05 kN (it settled before).
// Stepping up only at the bottom of a cycle (passive on paper) left +-0.05-0.08 kN at all three.
export const RATE_DECAY_TAU = 2.0;     // s

/** Next rate factor: at once up to a higher target, down to a lower one with RATE_DECAY_TAU. */
export function rateFactorStep(current: number, target: number, dt: number) {
  return target >= current ? target : current + (target - current) * Math.min(1, dt / RATE_DECAY_TAU);
}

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
