// Rope-level rate and creep terms on top of the rate-independent learned material (creep as in
// ml/rope_sim/time_effects.py; sources in docs/notes.md, "Rate and creep as rope-level terms" and
// "Nylon takes up more in its first fast loading"). Inertia is not here: the solver has the masses.

const LN10 = Math.log(10);
const CREEP_T0 = 1.0;                  // s
export interface TimeEffects {
  // First fast loading: past the largest load so far the rope carries an extra force that grows
  // with the law's force (relaxGain times its increase) and dies away with relaxTau (s).
  relaxGain: number;
  relaxTau: number;
  creepLoad: number;     // creep strain per decade of time / (load / break load)
  creepStrain: number;   // creep strain per decade of time / current strain (rubber)
}

/** The extra force of the first fast loading (N). `relax`: what is left of it at the largest load so
 *  far (law force `lawMax`), F: the law's force now. Below lawMax it falls as the rope unloads and comes
 *  back, less what has died away, as it is loaded again, so no cycle can gain energy from it. It must be
 *  taken at the strain of the moment: one substep late it fed every small swing (nylon crept over a bar). */
export function relaxForce(t: TimeEffects, relax: number, lawMax: number, F: number) {
  return Math.max(0, relax + t.relaxGain * (F - lawMax));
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

const NONE: TimeEffects = { relaxGain: 0, relaxTau: 1, creepLoad: 0, creepStrain: 0 };

// by rope key of the demo materials (time_effects.py TIME_EFFECTS). Nylon's relaxation: fitted to 39
// measured drops (tools/pmi_rate_forms.py), checked on others (tools/lanyard_rate_forms.py). The one
// polyester test found goes the other way (a slow pull predicts 7 % too little), so it has none.
export const TIME_EFFECTS: Record<string, TimeEffects> = {
  nylon: { ...NONE, relaxGain: 1.05, relaxTau: 0.046, creepLoad: 0.006 },
  polyester: { ...NONE, creepLoad: 0.0033 },
  steel: NONE,
  shockcord: { ...NONE, creepStrain: 0.015 },
};
