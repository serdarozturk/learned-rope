// Learned rope material in the axial chain preview: the per-rope energy networks of phase 3
// (ml/scripts/train.py, exported to public/model/ by ml/scripts/export_model.py, evaluated by
// src/material/ropeNet.ts). The axial law gets zero bending, twist and contact inputs; the
// chain's bending stiffness comes from the same network at zero tension (bendTable); the loading
// history (largest strain, strain at the last reversal, direction) comes from
// the chain, and the set (mean fiber rest strain) from the largest strain (export table).
import { loadRopeModel, RopeNet } from '../../src/material/ropeNet';
import { TIME_EFFECTS } from '../../src/material/timeEffects';
import { MATERIALS, RopeMaterial } from './materials';

let calls = 0, firstBuilds = 0, unloadBuilds = 0, directCalls = 0;

// known gaps of the model (docs/notes.md, "All four ropes" and the open items)
const CAVEATS: Record<string, string> = {
  rope3: 'stretch and bending stiffness come from the model (bending as in the unloaded rope), the strength lost over a bar from a table of the fibre simulation; the extra force of a first fast loading is fitted to published drop tests',
  braid: 'stretch and bending stiffness come from the model (bending as in the unloaded rope), the strength lost over a bar from a table of the fibre simulation; over a pin and at a cut the model is 4-6 % off',
  steel: 'stretch and bending stiffness come from the model (bending as in the unloaded rope), the strength lost over a bar from a table of the fibre simulation',
  elastic: 'stretch comes from the model, bending stiffness straight from the fibre simulation (too little data to learn it); no strength loss over a bar (no data); beyond 140 % stretch, where the cover locks, the model is not trained',
};

// demo material key -> rope in the model
const ROPE: Record<string, string> = { nylon: 'rope3', polyester: 'braid', steel: 'steel', shockcord: 'elastic' };

/** Tension (N) from strain, largest strain so far, strain at the last reversal, direction. */
function makeForce(net: RopeNet) {
  const { ref, mbl } = net.info;
  const x = new Float64Array(3), ctx = new Float64Array(net.nCtx), dg = new Float64Array(3);
  const iEpsLay = 0, iEm = 3, iEr = 4, iDir = 5, iSet = 14;
  const raw = (e: number, em: number, er: number, dir: number) => {
    calls++;
    x[0] = e / ref;
    ctx.fill(0);
    ctx[iEpsLay] = e / ref;   // a uniform segment: the lay average is the strain itself
    ctx[iEm] = em / ref; ctx[iEr] = er / ref; ctx[iDir] = dir;
    ctx[iSet] = net.setFromMax(em) / ref;
    net.setInput(x, ctx);
    net.energyGrad(dg);
    return dg[0] * mbl;
  };
  // Past the trained range continue linearly with the slope at its end, at least half the break
  // load per reference strain, so overloaded segments still stiffen until they break.
  const eHi = net.info.eps_train_max, kMin = 0.5 * mbl / ref;
  return (e: number, em: number, er: number, dir: number) => {
    if (e <= eHi) return Math.max(0, raw(e, Math.min(em, eHi), er, dir));
    const emc = Math.min(em, eHi);
    const f = raw(eHi, emc, er, dir);
    const k = Math.max(kMin, (f - raw(0.98 * eHi, emc, er, dir)) / (0.02 * eHi));
    return Math.max(0, f + k * (e - eHi));
  };
}

// Event-driven evaluation (roadmap decision 7). At a fixed loading history the force is a 1D
// curve of the strain, so the network runs only when the history changes and fills a table:
//  * first loading (strain at or above the largest so far): depends only on the strain at the
//    last reversal; one table per rope and (quantized) reversal strain, shared by all segments;
//  * unloading / reloading below the maximum: one table per quantized history (maximum,
//    reversal strain, direction), also shared by all segments. A network call costs ~0.2 ms
//    (3 x 256), and with one table per segment every swing of a hanging weight rebuilt all of
//    them (3800 rebuilds in 20 s); the segments of one rope mostly share their history.
export interface SegmentLaw {
  /** Force at the segment's history. commit = false: a probe (the solver's secant in each
   * iteration) that leaves the anchoring state alone; only the end-of-substep evaluation commits. */
  force(eps: number, em: number, er: number, dir: number, commit?: boolean): number;
}

function makeLawFactory(force: (e: number, em: number, er: number, dir: number) => number, s: number,
  eTop: number, setStrain: (em: number) => number) {
  const NF = 48, NU = 16, band = 2e-3 * s, q = 64 / s;
  const first = new Map<number, Float64Array>();
  type Curve = { t: Float64Array; lo: number; span: number };
  const unload = new Map<string, Curve>();
  const unloadCurve = (em: number, er: number, dir: number): Curve => {
    const kEm = Math.round(em / band), kEr = Math.round(er * q);
    const key = `${kEm}|${kEr}|${dir}`;
    let u = unload.get(key);
    if (!u) {
      if (unload.size > 4096) unload.clear();
      unloadBuilds++;
      const emq = kEm * band, erq = kEr / q;
      const lo = Math.min(setStrain(emq), emq) * 0.98, span = Math.max(emq - lo, 1e-9);
      const t = new Float64Array(NU + 1);
      for (let i = 0; i <= NU; i++) t[i] = force(lo + (span * i) / NU, emq, erq, dir);
      u = { t, lo, span };
      unload.set(key, u);
    }
    return u;
  };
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
  const firstAt = (eps: number, er: number) =>
    eps > eTop ? (directCalls++, force(eps, eps, er, 1)) : interp(firstCurve(er), (eps / eTop) * NF);
  const rawAt = (c: Curve, eps: number) => (eps <= c.lo ? 0 : interp(c.t, ((eps - c.lo) / c.span) * NU));
  return (): SegmentLaw => {
    // the segment keeps a reference to its current table: the map lookup only on a history change
    let kEm = NaN, kEr = NaN, kDir = 0;
    let cur: Curve = { t: new Float64Array(NU + 1), lo: 0, span: 1 };
    // Anchoring of the branch below the maximum. The network's branch levels are off by a few %
    // of the force (steel unloads from 8 % above the loading curve), as much as the width of a
    // small hysteresis loop, so the learned loop could run the wrong way round and create energy
    // every cycle (a 1000 kg block on steel oscillated up to 2.4..18 kN). A loop dissipates when
    // unloading gives back less than reloading took: an unloading branch must not start above
    // the force at the reversal, a reloading branch not below it, and reloading rejoins the
    // first-loading curve at the maximum. So the learned branch keeps its shape and gets an
    // offset: da at the strain ea where it began, fading out at the set strain (unloading) or
    // turning into d1, which meets the first-loading curve at eb = em - band (reloading).
    type Anchor = { cur: Curve; kDir: number; ea: number; da: number; d1: number; eb: number };
    let A: Anchor = { cur, kDir: 0, ea: 0, da: 0, d1: 0, eb: 0 };
    let lastE = 0, lastF = 0;   // the latest committed evaluation: the previous branch at a history change
    const branch = (a: Anchor, eps: number) => {
      if (eps <= a.cur.lo) return 0;
      const f = rawAt(a.cur, eps);
      if (a.kDir < 0) {
        const w = a.ea > a.cur.lo ? Math.min(Math.max((eps - a.cur.lo) / (a.ea - a.cur.lo), 0), 1) : 1;
        return f + a.da * w;
      }
      const t = a.eb - a.ea > 1e-12 ? Math.min(Math.max((eps - a.ea) / (a.eb - a.ea), 0), 1) : 1;
      return f + a.da * (1 - t) + a.d1 * t;
    };
    return {
      force(eps, em, er, dir, commit = true) {
        let F: number;
        if (eps >= em - band) F = firstAt(Math.max(eps, 0), er);
        else {
          let a = A;
          if (dir !== kDir || !(Math.abs(em - kEm) <= band / 2) || !(Math.abs(er - kEr) * q <= 0.5)) {
            const c = unloadCurve(em, er, dir);
            a = { cur: c, kDir: dir, ea: lastE, da: 0, d1: 0, eb: em - band };
            if (dir > 0) a.d1 = firstAt(a.eb, er) - rawAt(c, a.eb);
            // at the previous branch's force where it ended, but only in the direction that would
            // create energy: an unloading branch may start lower (a quick initial drop, as the
            // network learned for nylon, dissipates), not higher; a reloading branch the reverse
            const gap = lastF - branch(a, a.ea);
            a.da = dir < 0 ? Math.min(gap, 0) : Math.max(gap, 0);
            if (commit) { A = a; kEm = em; kEr = er; kDir = dir; }
          }
          F = branch(a, eps);
        }
        F = eps <= 0 ? 0 : Math.max(0, F);
        if (commit) { lastE = eps; lastF = F; }
        return F;
      },
    };
  };
}

function learned(base: RopeMaterial, net: RopeNet): RopeMaterial {
  const force = makeForce(net);
  const { ref, mbl, d, eps_train_max: eMax } = net.info;
  // strain where the unloading branch from em first reaches zero force (the chain's rest length
  // offset), tabulated once and interpolated. Found walking down from em: below the set the
  // network has no data and its branch may rise again towards zero strain (nylon, v11: zero
  // force from 9 % down after 18 %, positive again at 0), so a bisection over [0, em] that
  // requires zero force at 0 took the set as 0.
  const sMax = eMax, NT = 64, NS = 64;
  // Each entry (~10 ms) is made when it is first needed: all of them for four ropes took seconds of
  // the page's start. warm() makes one more, for idle moments.
  const setTab = new Float64Array(NT + 1).fill(NaN);
  setTab[0] = 0;
  const setAt = (i: number) => {
    if (!Number.isNaN(setTab[i])) return setTab[i];
    const em = (sMax * i) / NT;
    let lo = 0, hi = em;
    for (let j = NS - 1; j >= 0; j--) {
      const e = (em * j) / NS;
      if (force(e, em, em, -1) <= 0) { lo = e; hi = (em * (j + 1)) / NS; break; }
    }
    if (hi < em || lo > 0) {
      for (let it = 0; it < 16; it++) {
        const mid = (lo + hi) / 2;
        if (force(mid, em, em, -1) > 0) hi = mid; else lo = mid;
      }
    }
    return (setTab[i] = lo);
  };
  const warm = () => { const i = setTab.findIndex(Number.isNaN); if (i > 0) setAt(i); return i > 0; };
  const setStrain = (em: number) => {
    const u = Math.min(Math.max(em, 0) / sMax, 1) * NT;
    const i = Math.min(Math.floor(u), NT - 1), f = u - i;
    return setAt(i) + (setAt(i + 1) - setAt(i)) * f;
  };
  return {
    ...base,
    warm,
    key: base.key + '_learned',
    label: base.label + ' · learned',
    diameter: d,
    mbl,   // the model's forces are relative to the simulated break load
    tension: (e) => force(e, Math.max(e, 0), 0, 1),
    setStrain,
    branch: force,
    segmentLaw: makeLawFactory(force, ref, eMax, setStrain),
    // load reversals smaller than 0.5 % of the reference strain are vibration, not a new history
    reversalTol: 5e-3 * ref,
    trainedStrain: eMax,
    caveat: CAVEATS[ROPE[base.key]],
    time: TIME_EFFECTS[base.key],
    bendM: base.key === 'shockcord' ? linearBend(CORD_EI, d) : bendTable(net),
    // the shock cord has no cut data (its cut cases were not generated)
    cutEff: base.key === 'shockcord' ? undefined : cutTable(net),
    cutLabel: 'learned model',
  };
}

// Break load of a cut section from the utilisation network: first loading of a slab with a share
// c of its fibres cut (cut = brk = near2 = near8 = near32 = c, the slab at the cut), broken where
// the largest fibre utilisation reaches the level it has at the intact break (where the force
// reaches the break load); the force there over the break load. Against the fibre-level cut
// tests (docs/notes.md, "Cut ropes in the chain"): steel 0.87 / 0.75 / 0.57 for 1 / 2 / 3 outer
// wires (0.84 / 0.70 / 0.53), nylon 0.78 / 0.62 for three yarns / a strand (0.73 / 0.68),
// polyester 0.83 for a core yarn (0.90). Tabulated for c 0 .. 0.5 on first use (only the cut
// scene needs it): a coarse scan of the strain and a bisection, ~0.1 s per rope. Nylon brings its
// table with the model (cut_table): it is the one of its v11 networks, closer to the cut tests than the
// one of the v14 networks (docs/notes.md, "Nylon keeps its set up to the break").
const CUT_N = 20, CUT_MAX = 0.5;
function cutTable(net: RopeNet) {
  let f: ((c: number) => number) | null = null;
  return (c: number) => (f ??= readCutTable(net.info.cut_table ?? buildCutTable(net)))(c);
}
function buildCutTable(net: RopeNet): number[] {
  const { ref, mbl, eps_train_max: eTop } = net.info;
  const x = new Float64Array(3), ctx = new Float64Array(net.nCtx), dg = new Float64Array(3), u = new Float64Array(2);
  const col = (n: string) => net.index.context.findIndex((c) => c.name === n);
  const iL = col('eps_lay'), iEm = col('eps_max'), iEr = col('eps_rev'), iDir = col('dir'), iSet = col('set');
  const iDam = ['cut', 'brk', 'near2', 'near8', 'near32'].map(col);
  const ev = (e: number, c: number) => {
    x.fill(0); ctx.fill(0); x[0] = e / ref;
    ctx[iL] = e / ref; ctx[iEm] = e / ref; ctx[iEr] = 0; ctx[iDir] = 1; ctx[iSet] = net.setFromMax(e) / ref;
    for (const i of iDam) ctx[i] = c;   // these columns have scale 1
    net.setInput(x, ctx); net.energyGrad(dg); net.util(u);
    return [dg[0] * mbl, u[0]];
  };
  // first strain where test(e) holds: scan in STEPS, then bisect the bracket
  const STEPS = 40;
  const first = (test: (e: number) => boolean) => {
    let lo = 0, hi = -1;
    for (let i = 1; i <= STEPS; i++) { const e = eTop * i / STEPS; if (test(e)) { hi = e; break; } lo = e; }
    if (hi < 0) return -1;
    for (let it = 0; it < 12; it++) { const mid = (lo + hi) / 2; if (test(mid)) hi = mid; else lo = mid; }
    return hi;
  };
  const eB = first((e) => ev(e, 0)[0] >= mbl);
  const uB = ev(eB > 0 ? eB : eTop, 0)[1];
  const tab: number[] = [1];
  for (let j = 1; j <= CUT_N; j++) {
    const c = CUT_MAX * j / CUT_N;
    const e = first((s) => ev(s, c)[1] >= uB);
    const r = e > 0 ? ev(e, c)[0] / mbl : 0;
    tab.push(Math.min(tab[j - 1], Math.max(r, 0)));   // more cut, not stronger
  }
  return tab;
}
function readCutTable(tab: number[]) {
  const n = tab.length - 1;
  return (c: number) => {
    const v = Math.min(Math.max(c, 0) / CUT_MAX, 1) * n;
    const i = Math.min(Math.floor(v), n - 1), f = v - i;
    return tab[i] + (tab[i + 1] - tab[i]) * f;
  };
}

// Bending moment against curvature from the energy network (M = m_scale dg/dx1 mbl d), free bend
// at zero tension, first loading. Only this slice is used: under tension the network's moment
// does not vanish at zero curvature (an offset of up to ~0.15 N m for nylon at 0.2 strain, and
// sign changes for steel below kd 0.02: the training data has bends on pins and a few held free
// bends, no tensioned rope at small curvature), so the chain's bending stiffness does not follow
// the tension yet. The value at kd = 0 is subtracted (polyester -0.02 N m) and the curve made
// non-decreasing. kd up to 1 (bend radius = the rope diameter), 13 points, denser at small kd.
const BEND_KD_MAX = 1, BEND_N = 13;
function bendTable(net: RopeNet) {
  const { ref, k_ref, m_scale, mbl, d } = net.info;
  const x = new Float64Array(3), ctx = new Float64Array(net.nCtx), dg = new Float64Array(3);
  const col = (n: string) => net.index.context.findIndex((c) => c.name === n);
  const iKl = col('kd_lay'), iKm = col('kd_max'), iDir = col('dir'), iSet = col('set');
  const moment = (kd: number) => {
    x.fill(0); ctx.fill(0);
    x[1] = kd / k_ref;
    ctx[iKl] = kd / k_ref; ctx[iKm] = kd / k_ref; ctx[iDir] = 1; ctx[iSet] = net.setFromMax(0) / ref;
    net.setInput(x, ctx);
    net.energyGrad(dg);
    return m_scale * dg[1] * mbl * d;
  };
  const m0 = moment(0);
  const M: number[] = [];
  for (let i = 0; i < BEND_N; i++) {
    const kd = BEND_KD_MAX * (i / (BEND_N - 1)) ** 2;
    M.push(Math.max(i ? M[i - 1] : 0, moment(kd) - m0));
  }
  M[0] = 0;
  return { kdMax: BEND_KD_MAX, M };
}

// Shock cord: the network's zero-tension table gives EI ~5e-7 N m^2, 100x below the fibre-level
// held free bends it was trained on (2 cases, 86 settled rows at kd ~0.012 and under 0.2 % of
// the break load: EI 2.4e-5 / 5.5e-5 / 1.2e-4 at p10 / 50 / 90; the other three ropes' tables
// agree with their rows). Too few rows for the network to fit (open item 11), so the cord takes
// the median of those rows, linear in the curvature.
const CORD_EI = 5.5e-5;   // N m^2
function linearBend(EI: number, d: number) {
  const M: number[] = [];
  for (let i = 0; i < BEND_N; i++) M.push(EI / d * BEND_KD_MAX * (i / (BEND_N - 1)) ** 2);
  return { kdMax: BEND_KD_MAX, M };
}

/** The demo materials with the learned law, or [] (with a console warning) if the model is missing. */
export async function loadLearnedMaterials(read?: (name: string) => Promise<ArrayBuffer>): Promise<RopeMaterial[]> {
  try {
    const model = await loadRopeModel(read ? '' : import.meta.env.BASE_URL + 'model/', read);
    return MATERIALS.filter((m) => model.nets[ROPE[m.key]]).map((m) => learned(m, model.nets[ROPE[m.key]]));
  } catch (e) {
    console.warn('learned model not loaded (run ml/scripts/export_model.py):', e);
    return [];
  }
}

/** Network calls so far (for profiling). */
export const learnedStats = () => ({ calls, firstBuilds, unloadBuilds, directCalls });
