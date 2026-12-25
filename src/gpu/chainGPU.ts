// The axial rope chain of demo/rope/chain.ts on the GPU, with the learned material evaluated on
// the GPU (src/gpu/ropeNetGPU.ts). Same algorithm, step for step: tension-dependent mass
// scaling, prediction, contacts, XPBD length constraints solved directly along the chain with an
// active set, loading history, rate factor and creep, breaks.
//
// One workgroup of 256 threads per rope (thread i: node i and segment i), so a rope has at most
// 256 nodes; many ropes of the same material run in one dispatch. Up to MAX_PARTS different ropes
// that can touch each other share a workgroup (256 nodes together): they lie one after the other in
// its arrays, with a broken segment between them, so they go through every constraint pass
// together and a contact between two of them is one between two segments of a rope
// (demo/rope/ropeContacts.ts). Each part has its own constants, network, hand, box and peak. The tridiagonal solve (Thomas
// on the CPU) is parallel cyclic reduction in workgroup memory.
//
// Material: per segment two tables, as in demo/rope/learned.ts, but per segment instead of
// shared: first loading (49 points over the trained strain, for the quantized strain at the last
// reversal) and unloading (17 points from the set to the largest strain, for the quantized
// history). Each substep: [step] uses the tables of the current history (as the CPU does), then
// updates the history and appends the network inputs of the tables whose key changed; [args]
// turns the count into indirect dispatch sizes; [network] evaluates them; [gather] writes the
// tables for the next substep. Differences from the CPU: float32; an unloading table is built
// when the segment unloads or comes within half a band of it (the CPU builds it on first use),
// so the first substep of an unloading leg can use the previous table; unloading points past the
// trained strain continue with the smallest slope (0.5 break load per reference strain).
import { ACTIVE_PASSES, BEND_LOSS, BOX_MU, BREAK_HOLD, type Chain, FOLD_GAP, FOLD_GAP_SEG, SELF_BACK, SELF_MU, SELF_OPEN, SELF_RELAX, stiffnessFloor, WRAP_BEND, WRAP_EI, WRAP_LOSS_T, WRAP_STIFF_T } from '../../demo/rope/chain';
import type { RopeNet } from '../material/ropeNet';
import { NET_OUT, RopeNetGPU } from './ropeNetGPU';

export const CHAIN_MAX_NODES = 256;
const SEG_FLOATS = 36 + 66;
const NODE_FLOATS = 12;
const MAX_OB = 4;   // other ropes' boxes a rope keeps out of
const ROPE_WORDS = 28 + 4 * MAX_OB;
const NF = 48, NU = 16, NIN = 23;

// constant slots (uniform array of 256 floats)
const C = {
  mbl: 0, ref: 1, eTop: 2, band: 3, q: 4, kMin: 5, tol: 6, tau: 7, drag: 8, massScale: 9,
  massRelax: 10, groundMu: 11, iterations: 12, relaxGain: 13, relaxTau: 14, creepLoad: 15,
  creepStrain: 16, timeOn: 17, g: 18, nBars: 19, family: 20, nNodes: 21, setNT: 22, sMax: 23,
  setStep: 24, setN: 25, nRopes: 26, handK: 27, handMax: 28, diam: 29, weibullM: 30, bendOn: 31,
  setTab: 32, setExp: 100, bars: 164, bendTab: 232,
  bmOn: 239, bmKdMax: 240, bmEI0: 241, bmSweeps: 242, bmTab: 243, breakJ: 256, selfGap: 257, selfSkip: 258,
  nParts: 259, first: 260, partN: 261, starts: 262,   // starts: first node of each part (4)
  cap: 266,      // item capacity per part
} as const;
const N_CONST = 288;   // floats of constants per part (72 vec4)
export const MAX_PARTS = 4;
const BEND_N = 7;   // bend efficiencies at D/d = 1, 2, 4, ..., 64 (RopeMaterial.bendEff)
const BM_N = 13;    // bending moment table (RopeMaterial.bendM)

const WGSL_COMMON = /* wgsl */ `
struct Seg {
  L0: f32, epsMax: f32, epsSet: f32, fMax: f32,
  kSec: f32, k0: f32, epsF: f32, epsExt: f32,
  pad0: f32, dir: f32, epsRev: f32, relax: f32,   // relax, lawMax: timeEffects.relaxForce
  lawMax: f32, pad2: f32, creep: f32, tension: f32,
  strength: f32, broken: f32, over: f32, firstKey: f32,
  uEm: f32, uEr: f32, uDir: f32, uLo: f32,
  uSpan: f32, pad1: f32, aE: f32, aF: f32,       // anchoring of the unloading table (see
  aDa: f32, aD1: f32, aPend: f32, bend: f32,    // demo/rope/learned.ts): strain, force, offsets;
                                                // bend: strength factor over a bar (Chain.bend)
  wSide: f32, wBar: f32, wPhi: f32, wAng: f32,  // wrap round a bar (Chain.wrapSide): sense, bar,
                                                // angle between the nodes, arc
  tab: array<f32, 66>,   // [0, 49) first loading, [49, 66) unloading
}
@group(0) @binding(5) var<uniform> cst: array<vec4f, ${N_CONST / 4 * MAX_PARTS}>;
var<private> pt: u32 = 0u;   // the part this thread works on: its constants
fn C(i: u32) -> f32 { return cst[${N_CONST / 4}u * pt + i / 4u][i % 4u]; }
fn CP(q: u32, i: u32) -> f32 { return cst[${N_CONST / 4}u * q + i / 4u][i % 4u]; }
// the largest value over the parts: which passes run has to be the same for the whole workgroup
fn most(i: u32) -> f32 { return max(max(CP(0u, i), CP(1u, i)), max(CP(2u, i), CP(3u, i))); }
// the part node or segment i belongs to
fn partOf(i: u32) -> u32 {
  var q = 0u;
  for (var k = 1u; k < u32(CP(0u, ${C.nParts}u)); k++) { if (i >= u32(CP(0u, ${C.starts}u + k))) { q = k; } }
  return q;
}
`;

const WGSL_STEP = WGSL_COMMON + /* wgsl */ `
const WG = 256u;
const NF = ${NF}u;
const NU = ${NU}u;
const NIN = ${NIN}u;

struct Node { x: vec4f, v: vec4f, q: vec4f }   // q: mass, effective mass, contact radius, pinned
struct Rope {
  frame: u32, held: i32, tx: f32, ty: f32, tz: f32, S: u32, h: f32, boxI: i32,   // from the CPU
  time: f32, s: u32, lastFrame: u32, peak: f32, hx: f32, hy: f32, hz: f32, brokeAt: i32,
  sx: f32, sy: f32, sz: f32, pad1: u32,   // from the CPU: hand position at the frame start
  nOb: u32, pad2: u32, pad3: u32, pad4: u32,   // from the CPU, every frame: other ropes' boxes
  ob: array<vec4f, ${MAX_OB}>,                 // (Chain.obstacles): centre, half the side
  hold: f32, pad5: u32, pad6: u32, pad7: u32,  // s until the rope may break again (Chain.breakHold)
}
struct Items { count: array<atomic<u32>, ${MAX_PARTS}>, valid: array<atomic<u32>, ${MAX_PARTS}>, info: array<vec4u> }   // C.cap items per part

@group(0) @binding(0) var<storage, read_write> nodes: array<Node>;
@group(0) @binding(1) var<storage, read_write> segs: array<Seg>;
@group(0) @binding(2) var<storage, read_write> ropes: array<Rope>;
@group(0) @binding(3) var<storage, read_write> items: Items;
@group(0) @binding(4) var<storage, read_write> netIn: array<f32>;

// positions at the substep start (p) and the displacement in this substep (d), kept apart: a
// node moves g h^2 ~ 5e-8 m per substep under gravity, below the float32 spacing of a position
// of a few metres, so x += v h lost it and the velocity (x - p) / h came out without gravity
var<workgroup> sd: array<f32, ${3 * 256}>;
var<workgroup> sp: array<f32, ${3 * 256}>;
var<workgroup> sn: array<f32, ${3 * 256}>;    // path direction of each segment at its first node
var<workgroup> snB: array<f32, ${3 * 256}>;   // and at its second (differ when wrapped round a bar)
var<workgroup> sArc: array<f32, 256>;         // arc of each wrapped segment
var<workgroup> sw: array<f32, 256>;
var<workgroup> sA: array<f32, 256>;
var<workgroup> sB: array<f32, 256>;
var<workgroup> sC: array<f32, 256>;
var<workgroup> sR: array<f32, 256>;
var<workgroup> sCP: array<f32, 256>;
var<workgroup> sdl: array<f32, 256>;
var<workgroup> sbrk: array<f32, 256>;
var<workgroup> sT: array<f32, 256>;
var<workgroup> sAng: array<f32, 256>;   // turning angle at each node (bend factors); during the
                                        // constraints: signed angle of each wrapped segment
var<workgroup> sBar: array<i32, 256>;   // bar each segment lies on, -1: none (during the
                                        // constraints: 1 + the bar it is wrapped round, 0: none)
var<workgroup> sQ: array<f32, 256>;     // capstan friction (Chain.contacts): tension ratio across a
                                        // sliding node, 1: none, 0: the node is stuck
var<workgroup> sTb: array<f32, 256>;    // the bar a node rests on, -1: none
var<workgroup> flag: array<u32, ${MAX_PARTS}>;    // per part
var<workgroup> flagS: array<u32, ${MAX_PARTS}>;   // a row that is not stretched wants out (active-set priority)
var<workgroup> wTime: f32;
var<workgroup> wS: u32;
var<workgroup> wBoxI: array<i32, ${MAX_PARTS}>;   // the node a weight hangs on (-1: none), as Chain.boxNode
var<workgroup> wBox: array<vec4f, ${MAX_PARTS}>;     // that box's centre this iteration, half its side
var<workgroup> wMaxR: array<atomic<u32>, ${MAX_PARTS}>;   // largest overload ratio of the segments due to break (bits)

fn gd(i: u32) -> vec3f { return vec3f(sd[3u * i], sd[3u * i + 1u], sd[3u * i + 2u]); }
fn gp(i: u32) -> vec3f { return vec3f(sp[3u * i], sp[3u * i + 1u], sp[3u * i + 2u]); }
fn gn(k: u32) -> vec3f { return vec3f(sn[3u * k], sn[3u * k + 1u], sn[3u * k + 2u]); }
fn putd(i: u32, v: vec3f) { sd[3u * i] = v.x; sd[3u * i + 1u] = v.y; sd[3u * i + 2u] = v.z; }
// segment k as a vector, without forming the absolute positions
fn segVec(k: u32) -> vec3f { return (gp(k + 1u) - gp(k)) + (gd(k + 1u) - gd(k)); }
fn putp(i: u32, v: vec3f) { sp[3u * i] = v.x; sp[3u * i + 1u] = v.y; sp[3u * i + 2u] = v.z; }
fn putn(k: u32, v: vec3f) { sn[3u * k] = v.x; sn[3u * k + 1u] = v.y; sn[3u * k + 2u] = v.z; }
fn gnB(k: u32) -> vec3f { return vec3f(snB[3u * k], snB[3u * k + 1u], snB[3u * k + 2u]); }
fn putnB(k: u32, v: vec3f) { snB[3u * k] = v.x; snB[3u * k + 1u] = v.y; snB[3u * k + 2u] = v.z; }
// friction ratio across node i (1 at a stuck one)
fn qOf(i: u32) -> f32 { return select(sQ[i], 1.0, sQ[i] == 0.0); }

// ---- segments wrapped round bars (Chain.geom, Chain.wraps) ----
fn wrapPi(a: f32) -> f32 { return a - 6.2831853 * round(a / 6.2831853); }
fn barC(b: u32) -> vec2f { let o = ${C.bars}u + 8u * b; return vec2f(C(o), C(o + 1u)); }
fn barRc(b: u32) -> f32 { return C(${C.bars}u + 8u * b + 2u) + 0.5 * C(${C.diam}u); }   // rope-centre radius
// the bar's frame (Chain.barAxes): a bar along z works in xy, a vertical pole in xz along y
fn barV(b: u32) -> bool { return C(${C.bars}u + 8u * b + 6u) > 0.5; }
fn inP(p: vec3f, b: u32) -> vec2f { return select(p.xy, p.xz, barV(b)); }   // in-plane part
fn axP(p: vec3f, b: u32) -> f32 { return select(p.z, p.y, barV(b)); }       // axial part
fn fromP(u: vec2f, a: f32, b: u32) -> vec3f { return select(vec3f(u.x, u.y, a), vec3f(u.x, a, u.y), barV(b)); }
// node i relative to the axis of bar b (differences first: float32 keeps the displacement)
fn relBar(i: u32, b: u32) -> vec2f { return (inP(gp(i), b) - barC(b)) + inP(gd(i), b); }
// slip direction of node i (Chain.slipDir): on a bar its surface tangent, else the rope's
// direction, towards the higher indices; zero where it has none and (all = false) at nodes not
// stuck. Only for 1 <= i <= N - 2 when all.
fn slipT(i: u32, all: bool) -> vec3f {
  if (!all && sQ[i] != 0.0) { return vec3f(0.0); }
  var tg = vec3f(0.0);
  let j = i32(sTb[i]);
  if (j >= 0) { let rel = relBar(i, u32(j)); tg = fromP(vec2f(-rel.y, rel.x), 0.0, u32(j)); }
  else { tg = gnB(i - 1u) + gn(i); if (length(tg) < 1e-6) { return vec3f(0.0); } }
  let tl = length(tg);
  if (tl < 1e-12) { return vec3f(0.0); }
  let d = (gp(i + 1u) - gp(i - 1u)) + (gd(i + 1u) - gd(i - 1u));
  return tg / tl * select(1.0, -1.0, dot(tg, d) < 0.0);
}
// angle from node t to node t+1 round bar b in sense s, continued from ref
fn rawPhi(t: u32, s: f32, b: u32, ph0: f32) -> f32 {
  let p = relBar(t, b); let q = relBar(t + 1u, b);
  return ph0 + wrapPi(s * (atan2(q.y, q.x) - atan2(p.y, p.x)) - ph0);
}
// length and arc of segment t (sense s round bar b, 0: straight); writes its path directions
fn geom(t: u32, s: f32, b: u32, ph0: f32) -> vec2f {
  if (s != 0.0) {
    let R = barRc(b);
    let p = relBar(t, b); let q = relBar(t + 1u, b);
    let dP = max(length(p), R * (1.0 + 1e-6)); let dQ = max(length(q), R * (1.0 + 1e-6));
    let aP = atan2(p.y, p.x); let aQ = atan2(q.y, q.x);
    let phi = ph0 + wrapPi(s * (aQ - aP) - ph0);
    let alP = acos(min(R / dP, 1.0)); let alQ = acos(min(R / dQ, 1.0));
    let th = phi - alP - alQ;
    if (th > 0.0) {
      let tP = sqrt(max(dP * dP - R * R, 0.0)); let tQ = sqrt(max(dQ * dQ - R * R, 0.0));
      let gP = aP + s * alP; let gQ = aQ - s * alQ;
      let lxy = tP + tQ + R * th;
      let dz = axP(gp(t + 1u) - gp(t), b) + axP(gd(t + 1u) - gd(t), b);
      let L = sqrt(lxy * lxy + dz * dz); let f = lxy / L;
      putn(t, fromP(vec2f(-s * sin(gP) * f, s * cos(gP) * f), dz / L, b));
      putnB(t, fromP(vec2f(-s * sin(gQ) * f, s * cos(gQ) * f), dz / L, b));
      return vec2f(L, th);
    }
  }
  let dx = segVec(t); let len = max(length(dx), 1e-12);
  putn(t, dx / len); putnB(t, dx / len);
  return vec2f(len, 0.0);
}

// length of segment t at the substep start (positions gp only)
fn len0(t: u32, s: f32, b: u32, ph0: f32) -> f32 {
  let e = gp(t + 1u) - gp(t);
  if (s != 0.0) {
    let R = barRc(b);
    let p = inP(gp(t), b) - barC(b); let q = inP(gp(t + 1u), b) - barC(b);
    let dP = max(length(p), R * (1.0 + 1e-6)); let dQ = max(length(q), R * (1.0 + 1e-6));
    let phi = ph0 + wrapPi(s * (atan2(q.y, q.x) - atan2(p.y, p.x)) - ph0);
    let th = phi - acos(min(R / dP, 1.0)) - acos(min(R / dQ, 1.0));
    if (th > 0.0) {
      return length(vec2f(sqrt(max(dP * dP - R * R, 0.0)) + sqrt(max(dQ * dQ - R * R, 0.0)) + R * th, axP(e, b)));
    }
  }
  return length(e);
}
// share of the bending stiffness kept next to segment k (Chain.wrapBend)
fn wrapBend(k: u32, T: f32, free: bool) -> f32 {
  if (sBar[k] == 0) { return 1.0; }
  let EI = C(${C.bmEI0}u); let R = C(${C.bars}u + 8u * u32(sBar[k] - 1) + 2u) + 0.5 * C(${C.diam}u);
  if (EI > ${WRAP_EI.toFixed(4)} && !free) { return 0.0; }
  let Tc = select(EI / (R * R), ${WRAP_STIFF_T.toFixed(4)}, EI > ${WRAP_EI.toFixed(4)});
  let q = min(1.0, Tc / max(T, 1e-6));
  return clamp((${WRAP_BEND[1].toFixed(4)} - abs(sAng[k])) / ${(WRAP_BEND[1] - WRAP_BEND[0]).toFixed(4)}, 0.0, 1.0) * q * q;
}

// chain's set strain at the largest strain em (zero-force point of the unloading branch)
fn setStrain(em: f32) -> f32 {
  let nt = C(${C.setNT}u);
  let u = min(max(em, 0.0) / C(${C.sMax}u), 1.0) * nt;
  let i = u32(min(floor(u), nt - 1.0)); let f = u - f32(i);
  let a = C(${C.setTab}u + i); let b = C(${C.setTab}u + i + 1u);
  return a + (b - a) * f;
}
// export set table (mean fiber rest strain against the largest strain), network context
fn setFromMax(em: f32) -> f32 {
  let rf = C(${C.ref}u); let n = u32(C(${C.setN}u));
  let u = max(em, 0.0) / rf / C(${C.setStep}u);
  let vl = C(${C.setExp}u + n - 1u); let vp = C(${C.setExp}u + n - 2u);
  if (u >= f32(n - 1u)) { return rf * (vl + (vl - vp) * (u - f32(n - 1u))); }
  let i = u32(floor(u)); let f = u - f32(i);
  let a = C(${C.setExp}u + i); let b = C(${C.setExp}u + i + 1u);
  return rf * (a + (b - a) * f);
}

fn firstLoading(gk: u32, eps: f32) -> f32 {
  let eTop = C(${C.eTop}u);
  if (eps > eTop) {   // past the trained strain: linear, at least kMin
    let f1 = segs[gk].tab[NF]; let f0 = segs[gk].tab[NF - 1u];
    let k = max(C(${C.kMin}u), (f1 - f0) / (eTop / f32(NF)));
    return max(0.0, f1 + k * (eps - eTop));
  }
  let u = eps / eTop * f32(NF);
  let i = u32(min(max(floor(u), 0.0), f32(NF - 1u))); let f = u - f32(i);
  return segs[gk].tab[i] + (segs[gk].tab[i + 1u] - segs[gk].tab[i]) * f;
}

// with the extra force of a first fast loading (timeEffects.relaxForce)
fn withFast(k: u32, f: f32) -> f32 {
  let gain = C(${C.relaxGain}u);
  if (C(${C.timeOn}u) < 0.5 || gain <= 0.0 || f <= 0.0) { return f; }
  return f + max(0.0, segs[k].relax + gain * (f - segs[k].lawMax));
}
fn lawTension(gk: u32, eps: f32) -> f32 {
  if (eps <= 0.0) { return 0.0; }
  let em = segs[gk].epsMax; let band = C(${C.band}u);
  if (eps >= em - band) { return firstLoading(gk, eps); }
  // the unloading table, if it belongs to this history; it is requested when the segment comes
  // within half a band of unloading, so a fast drop can find it one substep late: then a
  // straight line from the first-loading force at the maximum down to the set strain
  let ok = segs[gk].uSpan > 0.0 && abs(em - segs[gk].uEm) <= band && segs[gk].uDir == segs[gk].dir
    && abs(segs[gk].epsRev - segs[gk].uEr) * C(${C.q}u) <= 1.0;
  if (!ok) {
    let es = segs[gk].epsSet;
    if (eps <= es) { return 0.0; }
    return firstLoading(gk, em) * (eps - es) / max(em - es, 1e-9);
  }
  let lo = segs[gk].uLo;
  if (eps <= lo) { return 0.0; }
  let f = unloadRaw(gk, eps);
  if (segs[gk].aPend > 0.5) { return max(0.0, f); }
  let ea = segs[gk].aE;
  if (segs[gk].uDir < 0.0) {
    let w = select(1.0, clamp((eps - lo) / (ea - lo), 0.0, 1.0), ea > lo);
    return max(0.0, f + segs[gk].aDa * w);
  }
  let eb = segs[gk].uEm - C(${C.band}u);
  let tt = select(1.0, clamp((eps - ea) / (eb - ea), 0.0, 1.0), eb - ea > 1e-12);
  return max(0.0, f + segs[gk].aDa * (1.0 - tt) + segs[gk].aD1 * tt);
}
fn unloadRaw(gk: u32, eps: f32) -> f32 {
  let lo = segs[gk].uLo;
  if (eps <= lo) { return 0.0; }
  let u = (eps - lo) / segs[gk].uSpan * f32(NU);
  let i = u32(min(max(floor(u), 0.0), f32(NU - 1u))); let f = clamp(u - f32(i), 0.0, 1.0);
  let a = segs[gk].tab[NF + 1u + i]; let b = segs[gk].tab[NF + 2u + i];
  return a + (b - a) * f;
}
// offsets of a new unloading table, on its first substep (demo/rope/learned.ts): continuous with
// the previous branch at aE only where it would otherwise create energy; a reloading table meets
// the first-loading curve at em - band
fn anchor(gk: u32) {
  if (segs[gk].aPend < 0.5) { return; }
  let em = segs[gk].epsMax; let band = C(${C.band}u);
  let ok = segs[gk].uSpan > 0.0 && abs(em - segs[gk].uEm) <= band && segs[gk].uDir == segs[gk].dir
    && abs(segs[gk].epsRev - segs[gk].uEr) * C(${C.q}u) <= 1.0;
  if (!ok) { return; }
  let ea = segs[gk].aE; let eb = segs[gk].uEm - band;
  var d1 = 0.0;
  if (segs[gk].uDir > 0.0) { d1 = firstLoading(gk, eb) - unloadRaw(gk, eb); }
  let gap = segs[gk].aF - select(0.0, unloadRaw(gk, ea), ea > segs[gk].uLo);
  segs[gk].aDa = select(max(gap, 0.0), min(gap, 0.0), segs[gk].uDir < 0.0);
  segs[gk].aD1 = d1;
  segs[gk].aPend = 0.0;
}

fn writeItem(at: u32, e: f32, em: f32, er: f32, dir: f32, gk: u32, slot: u32, extra: f32) {
  let idx = pt * u32(C(${C.cap}u)) + at;
  let o = idx * NIN; let rf = C(${C.ref}u);
  for (var i = 0u; i < NIN; i++) { netIn[o + i] = 0.0; }
  let emc = min(em, C(${C.eTop}u));
  netIn[o] = e / rf;
  netIn[o + 3u] = e / rf;              // eps_lay
  netIn[o + 6u] = emc / rf;            // eps_max
  netIn[o + 7u] = er / rf;             // eps_rev
  netIn[o + 8u] = dir;                  // dir
  netIn[o + 17u] = setFromMax(emc) / rf;   // set
  netIn[o + 18u + u32(C(${C.family}u))] = 1.0;
  items.info[idx] = vec4u(gk, slot, bitcast<u32>(extra), 0u);
}

// position-based Coulomb friction on the displacement d of this substep
fn friction(d: vec3f, nrm: vec3f, pen: f32, mu: f32) -> vec3f {
  let tg = d - dot(d, nrm) * nrm;
  let dt = length(tg);
  if (dt < 1e-12) { return d; }
  return d - tg * min(1.0, mu * pen / dt);
}

// out of a box through the face the node is least deep behind (Chain.pushOut); rel: from the
// box centre, pe: depths behind the faces
fn pushBox(d: vec3f, rel: vec3f, pe: vec3f) -> vec3f {
  let s = boxOut(rel, pe);
  let pp = length(s);
  return friction(d + s, s / pp, pp, C(${C.groundMu}u));
}
// the shift out of a box through the face it is least deep behind (Chain.pushOut)
fn boxOut(rel: vec3f, pe: vec3f) -> vec3f {
  if (pe.x < pe.y && pe.x <= pe.z) { return vec3f(select(-1.0, 1.0, rel.x >= 0.0) * pe.x, 0.0, 0.0); }
  if (pe.z < pe.y) { return vec3f(0.0, 0.0, select(-1.0, 1.0, rel.z >= 0.0) * pe.z); }
  return vec3f(0.0, select(-1.0, 1.0, rel.y >= 0.0) * pe.y, 0.0);
}

// bending moment at curvature x diameter kd (materials.ts bendMoment)
fn bendMom(kd: f32) -> f32 {
  let n = ${BM_N - 1}.0; let kdMax = C(${C.bmKdMax}u);
  if (kd >= kdMax) { return C(${C.bmTab + BM_N - 1}u) * kd / kdMax; }
  let u = sqrt(max(kd, 0.0) / kdMax) * n;
  let fi = min(floor(u), n - 1.0); let i = u32(fi);
  let k0 = kdMax * (fi / n) * (fi / n); let k1 = kdMax * ((fi + 1.0) / n) * ((fi + 1.0) / n);
  let a = C(${C.bmTab}u + i); let b = C(${C.bmTab}u + i + 1u);
  return a + (b - a) * (kd - k0) / (k1 - k0);
}

// bend efficiency at D/d over the wrap angle (materials.ts bendEfficiency)
fn bendEff(Dd: f32, wrap: f32) -> f32 {
  let u = clamp(log2(max(Dd, 1e-6)), 0.0, ${BEND_N - 1}.0);
  let i = u32(min(floor(u), ${BEND_N - 2}.0)); let f = u - f32(i);
  let a = C(${C.bendTab}u + i); let b = C(${C.bendTab}u + i + 1u);
  return 1.0 - (1.0 - (a + (b - a) * f)) * min(1.0, max(wrap, 0.0) / 3.14159265);
}

// ---- weights against the other ropes of the workgroup (boxContact in ropeContacts.ts) ----
// node a of part pa (its weight when aBox) against the weight of part pb: the correction over the
// sum of the inverse masses, for a (the weight gets the opposite)
fn boxPair(a: u32, pa: u32, aBox: bool, pb: u32, h: f32, open: bool) -> vec3f {
  let b = u32(CP(pb, ${C.first}u)) + u32(wBoxI[pb]); let W = sw[a] + sw[b];
  let ra = select(0.5 * CP(pa, ${C.diam}u), wBox[pa].w, aBox); let E = wBox[pb].w + ra;
  var r0 = gp(a) - gp(b);
  r0.y += wBox[pb].w + 0.5 * CP(pb, ${C.diam}u) - select(0.0, wBox[pa].w + 0.5 * CP(pa, ${C.diam}u), aBox);
  let dd = gd(a) - gd(b);
  let rel = r0 + select(dd, vec3f(0.0), open);
  let pe = vec3f(E) - abs(rel);
  if (pe.x <= 0.0 || pe.y <= 0.0 || pe.z <= 0.0 || W == 0.0) { return vec3f(0.0); }
  let o = boxOut(rel, pe); let dep = length(o); let nn = o / dep;
  var pen = dep;
  if (!aBox) {   // a rope node: no deeper than it was, an old overlap opens slowly
    let sep = E - dep;
    let sep0 = select(dot(nn, r0), sep + max(${SELF_OPEN.toFixed(4)} * h, ${SELF_BACK.toFixed(4)} * dep), open);
    pen = min(E, sep0) - sep;
    if (pen <= 0.0) { return vec3f(0.0); }
  }
  var c = nn * pen;
  if (!open) {
    let tg = dd - dot(dd, nn) * nn; let l = length(tg);
    if (l > 1e-12) { c -= tg * min(1.0, ${BOX_MU.toFixed(4)} * pen / l); }
  }
  return c / W;
}
// all of them on node n of part pt
// bx: for a weight, the rope nodes of other parts that may touch it in this substep, as bits
fn boxPush(n: u32, pt: u32, isBox: bool, bx: array<u32, 8>, h: f32, open: bool) -> vec3f {
  var c = vec3f(0.0);
  for (var q = 0u; q < u32(CP(0u, ${C.nParts}u)); q++) {
    if (q == pt) { continue; }
    let n0 = u32(CP(q, ${C.first}u));
    if (wBoxI[q] >= 0) {
      // (two weights: seen from the first part by both, so the corrections are opposite)
      if (isBox && q < pt) { c -= boxPair(n0 + u32(wBoxI[q]), q, true, pt, h, open); }
      else { c += boxPair(n, pt, isBox, q, h, open); }
    }
  }
  if (isBox) {
    for (var a = 0u; a < 8u; a++) {
      var bits = bx[a];
      while (bits != 0u) {
        let i = 32u * a + firstTrailingBit(bits);
        bits &= bits - 1u;
        c -= boxPair(i, partOf(i), false, pt, h, open);
      }
    }
  }
  return sw[n] * c;
}

// ---- the rope against itself (Chain.selfContacts) ----
struct Near { s: f32, t: f32, v: vec3f }
// nearest points of the segments a0 + s u and a0 - r + t v (Chain.closest): fractions, and the
// vector from the first to the second
fn closest(u: vec3f, v: vec3f, r: vec3f) -> Near {
  let A = max(dot(u, u), 1e-12); let E = max(dot(v, v), 1e-12);
  let B = dot(u, v); let c = dot(u, r); let f = dot(v, r);
  let den = A * E - B * B;
  var s = 0.5;   // parallel: the middle
  if (den > 1e-5 * A * E) { s = clamp((B * f - c * E) / den, 0.0, 1.0); }
  let t = clamp((B * s + f) / E, 0.0, 1.0);
  s = clamp((B * t - c) / A, 0.0, 1.0);
  return Near(s, t, t * v - s * u - r);
}
fn inner(n: Near) -> bool { return n.s > 0.0 && n.s < 1.0 && n.t > 0.0 && n.t < 1.0; }
// axial distance of wrapped segment j from i at the angle th round their bar b
fn axAt(i: u32, j: u32, b: u32, u: f32, v: f32, now: f32) -> f32 {
  let p0 = axP(gp(j) - gp(i), b) + v * axP(gp(j + 1u) - gp(j), b) - u * axP(gp(i + 1u) - gp(i), b);
  return p0 + now * ((1.0 - v) * axP(gd(j), b) + v * axP(gd(j + 1u), b) - (1.0 - u) * axP(gd(i), b) - u * axP(gd(i + 1u), b));
}
// correction of the contact between segments i < j, to be applied to node n (one of their four);
// open: the overlap the substep starts with, opened a step at the start positions
fn selfPush(i: u32, j: u32, n: u32, h: f32, open: bool) -> vec3f {
  let pi1 = partOf(i); let pj1 = partOf(j);
  let gap = 0.5 * (CP(pi1, ${C.selfGap}u) + CP(pj1, ${C.selfGap}u)); let now = select(1.0, 0.0, open);
  var s = 0.0; var t = 0.0; var nn = vec3f(0.0); var sep = 0.0; var sep0 = 0.0; var mu = select(${SELF_MU.toFixed(4)}, 0.0, open);
  if (pi1 == pj1 && sBar[i] > 0 && sBar[i] == sBar[j]) {   // both wrapped round the same bar: along it
    let b = u32(sBar[i] - 1);
    let f = sAng[i]; let g = sAng[j];
    if (abs(f) < 1e-6 || abs(g) < 1e-6) { return vec3f(0.0); }
    let pi = relBar(i, b); let pj = relBar(j, b);
    let ai = atan2(pi.y, pi.x);
    let aj = ai + 0.5 * f + wrapPi(atan2(pj.y, pj.x) + 0.5 * g - ai - 0.5 * f) - 0.5 * g;
    let lo = max(min(ai, ai + f), min(aj, aj + g)); let hi = min(max(ai, ai + f), max(aj, aj + g));
    if (hi <= lo) { return vec3f(0.0); }
    if (axAt(i, j, b, (lo - ai) / f, (lo - aj) / g, now) * axAt(i, j, b, (hi - ai) / f, (hi - aj) / g, now) < 0.0) { return vec3f(0.0); }
    let mid = 0.5 * (lo + hi);
    s = (mid - ai) / f; t = (mid - aj) / g;
    sep0 = axAt(i, j, b, s, t, 0.0); sep = axAt(i, j, b, s, t, now);
    let sg = select(-1.0, 1.0, sep0 >= 0.0);
    sep0 *= sg; sep *= sg; mu = 0.0;
    nn = fromP(vec2f(0.0), sg, b);
  } else {
    let u0 = gp(i + 1u) - gp(i); let v0 = gp(j + 1u) - gp(j); let r0 = gp(i) - gp(j);
    let q = closest(u0 + now * (gd(i + 1u) - gd(i)), v0 + now * (gd(j + 1u) - gd(j)), r0 + now * (gd(i) - gd(j)));
    let d = length(q.v);
    if (d >= gap && !inner(q)) { return vec3f(0.0); }
    let q0 = closest(u0, v0, r0);
    let d0 = length(q0.v);
    s = q.s; t = q.t;
    var crossed = inner(q) && inner(q0) && dot(q.v, q0.v) < 0.0;
    if (crossed) {   // by motion through each other, not by turning through parallel
      let m = mix(gd(j), gd(j + 1u), t) - mix(gd(i), gd(i + 1u), s);
      crossed = dot(m, q0.v) < -0.5 * (d + d0) * d0;
    }
    if (d >= gap && !crossed) { return vec3f(0.0); }
    let sg = select(1.0, -1.0, crossed);
    sep0 = d0; sep = sg * d;
    if (d > 1e-6) { nn = q.v * (sg / d); } else if (d0 > 1e-6) { nn = q0.v / d0; } else { nn = vec3f(0.0, 1.0, 0.0); }
  }
  let pen = min(gap, sep0 + select(0.0, max(${SELF_OPEN.toFixed(4)} * h, ${SELF_BACK.toFixed(4)} * (gap - sep0)), open)) - sep;
  if (pen <= 0.0) { return vec3f(0.0); }
  let b0 = 1.0 - s; let b2 = 1.0 - t;
  let W = sw[i] * b0 * b0 + sw[i + 1u] * s * s + sw[j] * b2 * b2 + sw[j + 1u] * t * t;
  if (W == 0.0) { return vec3f(0.0); }
  var tg = vec3f(0.0);
  if (mu > 0.0) {   // tangential motion in this substep, cut by mu x depth
    tg = mix(gd(j), gd(j + 1u), t) - mix(gd(i), gd(i + 1u), s);
    tg -= dot(tg, nn) * nn;
    let dt = length(tg);
    tg *= select(0.0, min(1.0, mu * pen / dt), dt > 1e-12);
  }
  let c = (nn * pen - tg) * (${SELF_RELAX.toFixed(4)} / W);
  var f = 0.0;
  if (n == i) { f = -b0; } else if (n == i + 1u) { f = -s; } else if (n == j) { f = b2; } else { f = t; }
  return c * (f * sw[n]);
}

@compute @workgroup_size(256)
fn stepMain(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let r = wg.x;
  pt = partOf(t);
  let rr = r * u32(C(${C.nParts}u)) + pt;   // this part's entry in ropes
  let n0 = u32(C(${C.first}u)); let mp1 = u32(C(${C.partN}u)) - 1u;   // its first node, its segments
  let li = i32(t) - i32(n0);   // the node's index in its own rope
  let N = u32(CP(0u, ${C.nNodes}u)); let m = N - 1u;   // all parts together
  let gi = r * N + t; let gk = r * m + t;
  let isNode = t < N; let isSeg = t < m;

  if (t == n0) {
    var rp = ropes[rr];
    if (rp.lastFrame != rp.frame) { rp.lastFrame = rp.frame; rp.s = 0u; }   // a new frame
    rp.time += rp.h;
    ropes[rr].lastFrame = rp.lastFrame; ropes[rr].s = rp.s; ropes[rr].time = rp.time;
    if (t == 0u) { wTime = rp.time; wS = rp.s; }
    wBoxI[pt] = -1;
    atomicStore(&wMaxR[pt], 0u);
  }
  let h = ropes[rr].h; let S = ropes[rr].S; let held = ropes[rr].held;
  let tgtPos = vec3f(ropes[rr].tx, ropes[rr].ty, ropes[rr].tz);
  let handFrom = vec3f(ropes[rr].sx, ropes[rr].sy, ropes[rr].sz);

  // ---- tensions of the last substep (mass scaling), broken flags ----
  if (isSeg) {
    anchor(gk);
    sT[t] = segs[gk].tension / segs[gk].L0;
    sbrk[t] = segs[gk].broken;
    if (sbrk[t] > 1.5) { segs[gk].broken = 1.0; }   // broke last substep: its ends get the kick now
  }
  workgroupBarrier();
  let time = wTime; let s = wS;

  // ---- mass scaling and prediction ----
  var x = vec3f(0.0); var v = vec3f(0.0); var q = vec4f(0.0); var w = 0.0;
  var vPrev = vec3f(0.0); var cst = 0.0;   // last substep's velocity, friction state (v.w)
  var clr = 0.0;                           // has been above the weight's box (x.w)
  if (isNode) {
    let nd = nodes[gi];
    x = nd.x.xyz; v = nd.v.xyz; q = nd.q; clr = nd.x.w;
    vPrev = v; cst = nd.v.w;
    let mass = q.x;
    if (q.y < 0.0) { v *= min(1.0, -q.y / mass); q.y = mass; }   // mass added at rest (setNode)
    if (q.w > 0.5) { w = 0.0; q.y = mass; }
    else {
      let tl = select(0.0, sT[max(t, 1u) - 1u], t > 0u);
      let tr = select(0.0, sT[t], t < m);
      let tgt = max(mass, C(${C.massScale}u) * max(tl, tr) * h * h);
      var me = max(q.y, mass);
      if (tgt > me) { v *= me / tgt; me = tgt; }
      else { me = max(mass, me + (tgt - me) * (1.0 - exp(-h / C(${C.massRelax}u)))); }
      q.y = me; w = 1.0 / me;
    }
    // a weight's box: the node Chain.boxNode names (the CPU sets it). A rule on the node's radius
    // here picked any of several weights (the capstan test hangs one on each end), whichever
    // thread wrote last: the box, its contacts and its lift came from either end at random
    if (li == ropes[rr].boxI) {
      wBoxI[pt] = li;
      // below its resting height (it grows with the weight): lifted there without a velocity
      // (Chain.startContacts)
      if (w > 0.0) { x.y = max(x.y, 2.0 * q.z + 0.5 * C(${C.diam}u)); }
      wBox[pt] = vec4f(x - vec3f(0.0, q.z + 0.5 * C(${C.diam}u), 0.0), q.z);
    }
    putp(t, x);
    // the two ends of a segment that has just broken part sideways (Chain.breakSeed)
    // (equal and opposite impulses breakSeed x mu x L0, golden angle along the rope)
    if (w > 0.0 && t < m && sbrk[t] > 1.5) {   // upper end of segment t
      let a = 2.3999632 * f32(li);
      v -= C(${C.breakJ}u) * segs[gk].L0 / q.x * vec3f(cos(a), 0.0, sin(a));
    }
    if (w > 0.0 && t > 0u && sbrk[max(t, 1u) - 1u] > 1.5) {   // lower end of segment t - 1
      let a = 2.3999632 * f32(li - 1);
      v += C(${C.breakJ}u) * segs[gk - 1u].L0 / q.x * vec3f(cos(a), 0.0, sin(a));
    }
    var d = vec3f(0.0);
    if (w > 0.0) {
      v.y -= C(${C.g}u) * h * mass * w;
      d = v * h;
    }
    if (li == held && w > 0.0) {   // the hand: a stiff spring with a force cap (Chain.step)
      let k = C(${C.handK}u);
      var aim = handFrom + (tgtPos - handFrom) * (f32(s + 1u) / f32(S)) - x;   // relative to x
      let al = length(aim);
      if (k * al > C(${C.handMax}u)) { aim *= C(${C.handMax}u) / (k * al); }
      let me = 1.0 / w; let kh = k * h * h;
      d = (me * d + kh * aim) / (me + kh);
      w = 1.0 / (me + kh);
    }
    putd(t, d);
    sw[t] = w;
  }
  workgroupBarrier();
  // a node that starts the substep inside a box is moved out of it without a velocity: the start
  // position moves, the predicted displacement stays (Chain.startContacts)
  if (isNode && w > 0.0 && (wBoxI[pt] >= 0 || ropes[rr].nOb > 0u)) {
    var xs = gp(t);
    let isBox = li == wBoxI[pt];
    if (wBoxI[pt] >= 0 && !isBox && clr > 0.5) {
      let rel = xs - wBox[pt].xyz;
      let pe = vec3f(wBox[pt].w + 0.5 * C(${C.diam}u)) - abs(rel);
      if (pe.x > 0.0 && pe.y > 0.0 && pe.z > 0.0) { xs += boxOut(rel, pe); }
    }
    let bo = select(0.0, q.z + 0.5 * C(${C.diam}u), isBox);
    let e = select(0.5 * C(${C.diam}u), q.z, isBox);
    for (var j = 0u; j < ropes[rr].nOb; j++) {
      let ob = ropes[rr].ob[j];
      let rel = xs - vec3f(0.0, bo, 0.0) - ob.xyz;
      let pe = vec3f(ob.w + e) - abs(rel);
      if (pe.x > 0.0 && pe.y > 0.0 && pe.z > 0.0) { xs += boxOut(rel, pe); }
    }
    putp(t, xs);
  }
  workgroupBarrier();

  // ---- wraps round bars: start and end (Chain.wraps) ----
  let nBars = u32(C(${C.nBars}u));
  var wSide = 0.0; var wBar = 0u; var wPhi = 0.0;
  if (isSeg && sbrk[t] < 0.5 && nBars > 0u) {
    wSide = segs[gk].wSide; wBar = u32(segs[gk].wBar); wPhi = segs[gk].wPhi;
    if (wSide != 0.0) {
      wPhi = rawPhi(t, wSide, wBar, wPhi);
      if (geom(t, wSide, wBar, wPhi).y <= 0.0) { wSide = 0.0; }
    } else {
      for (var b = 0u; b < nBars; b++) {
        let o = ${C.bars}u + 8u * b;
        let e = inP(segVec(t), b); let ee = dot(e, e);
        if (ee <= 1e-18) { continue; }
        let e0 = inP(gp(t + 1u) - gp(t), b);
        let zm = axP(gp(t), b) + axP(gd(t), b) + 0.5 * axP(segVec(t), b);
        if (zm < C(o + 3u) || zm > C(o + 4u)) { continue; }
        let a = relBar(t, b);
        let u = -dot(a, e) / ee;
        if (u <= 0.0 || u >= 1.0) { continue; }
        let crossNow = e.x * -a.y - e.y * -a.x;
        let a0 = inP(gp(t), b) - barC(b);
        let crossOld = e0.x * -a0.y - e0.y * -a0.x;
        if (abs(crossNow) / sqrt(ee) >= barRc(b) && crossNow * crossOld >= 0.0) { continue; }
        let side = select(crossNow, crossOld, crossOld != 0.0);
        wSide = select(1.0, -1.0, side < 0.0); wBar = b;
        let ph = rawPhi(t, wSide, b, 0.0);
        wPhi = ph - 6.2831853 * floor(ph / 6.2831853);
        // near a full turn: the nodes almost coincide, no wrap (Chain.wraps)
        if (wPhi > 4.712389) { wSide = 0.0; continue; }
        if (geom(t, wSide, b, wPhi).y <= 0.0) { wSide = 0.0; } else { break; }
      }
    }
    segs[gk].wSide = wSide; segs[gk].wBar = f32(wBar); segs[gk].wPhi = wPhi;
  }
  // which segments are wrapped, for the bending pass and the friction (sBar is rewritten after
  // the constraints)
  if (isSeg) { sBar[t] = select(0, i32(wBar) + 1, wSide != 0.0); }
  workgroupBarrier();

  // ---- capstan friction states (Chain.contacts) ----
  // per node first: mu phi (sCP), slip speed (sdl), last state (sA), the bar it rests on (sTb);
  // then each run of nodes on a bar sticks or slides as one
  sQ[t] = 1.0; sTb[t] = -1.0;
  let anyBars = most(${C.nBars}u) > 0.5;
  if (anyBars) {
    if (isSeg) { sArc[t] = geom(t, wSide, wBar, wPhi).y; }   // path directions at the start
    workgroupBarrier();
    var mphi = 0.0; var u = 0.0;
    if (isNode && t >= 1u && t < m && sbrk[t - 1u] < 0.5 && sbrk[t] < 0.5) {
      let a = gnB(t - 1u); let b = gn(t);
      let xi = gp(t) + gd(t);
      for (var bi = 0u; bi < nBars; bi++) {   // the corner of a node resting on a bar
        let o = ${C.bars}u + 8u * bi;
        if (C(o + 5u) <= 0.0 || axP(xi, bi) < C(o + 3u) || axP(xi, bi) > C(o + 4u)) { continue; }
        if (length(inP(xi, bi) - vec2f(C(o), C(o + 1u))) > C(o + 2u) + q.z + 0.1 * C(${C.diam}u)) { continue; }
        // the turn round the bar's axis only (Chain.contacts)
        let ai = inP(a, bi); let bb = inP(b, bi);
        mphi += C(o + 5u) * abs(atan2(ai.x * bb.y - ai.y * bb.x, dot(ai, bb)));
        sTb[t] = f32(bi);
        break;
      }
      // half the arc of each wrapped segment next to it
      if (sBar[t - 1u] > 0) { mphi += 0.5 * C(${C.bars}u + 8u * u32(sBar[t - 1u] - 1) + 5u) * sArc[t - 1u]; }
      if (sBar[t] > 0) { mphi += 0.5 * C(${C.bars}u + 8u * u32(sBar[t] - 1) + 5u) * sArc[t]; }
      let tg = slipT(t, true);
      if (mphi < 1e-6 || dot(tg, tg) == 0.0) { mphi = 0.0; } else { u = dot(vPrev, tg); }
    }
    sCP[t] = mphi; sdl[t] = u; sA[t] = cst;
    workgroupBarrier();
    if (mphi > 0.0) {
      var i0 = t; var i1 = t + 1u;
      while (i0 > 1u && sCP[i0 - 1u] > 0.0 && t - i0 < 128u) { i0 -= 1u; }
      while (i1 < m && sCP[i1] > 0.0 && i1 - t < 128u) { i1 += 1u; }
      var mp = 0.0; var uu = 0.0; var np = 0u; var nm = 0u; var ns = 0u;
      for (var i = i0; i < i1; i++) {
        mp += sCP[i]; uu += sdl[i];
        if (sA[i] == 1.0) { np += 1u; } else if (sA[i] == -1.0) { nm += 1u; } else if (sA[i] == 2.0) { ns += 1u; }
      }
      uu /= f32(i1 - i0);
      var st = 0.0;
      if (np + nm + ns > 0u) { st = select(select(-1.0, 1.0, np >= nm), 2.0, ns >= np && ns >= nm); }
      let qq = exp(mp);
      let Ta = segs[r * m + i0 - 1u].tension; let Tb = segs[r * m + i1 - 1u].tension;
      if (st == 0.0) { st = select(2.0, sign(uu), abs(uu) > 1e-3); }   // Chain.capstanSlip
      else if (st == 2.0) {
        if (Tb > qq * Ta * (1.0 + 1e-6) + 1e-6) { st = 1.0; }
        else if (Ta > qq * Tb * (1.0 + 1e-6) + 1e-6) { st = -1.0; }
      } else if (uu * st <= 0.0) { st = 2.0; }
      // a stuck run holds inside too: its tightest segment may exceed the outer tensions only by
      // the friction on either side of it, else that side slides towards it (Chain.contacts)
      if (st == 2.0 && i1 - i0 >= 2u) {
        var km = i0; var Tm = segs[r * m + i0].tension;
        for (var k = i0 + 1u; k + 1u < i1; k++) { let Tk = segs[r * m + k].tension; if (Tk > Tm) { Tm = Tk; km = k; } }
        var mL = 0.0; var mR = 0.0;
        for (var i = i0; i < i1; i++) { if (i <= km) { mL += sCP[i]; } else { mR += sCP[i]; } }
        if (t <= km && Tm > exp(mL) * Ta * (1.0 + 1e-6) + 1e-6) { st = 1.0; }
        if (t > km && Tm > exp(mR) * Tb * (1.0 + 1e-6) + 1e-6) { st = -1.0; }
      }
      cst = st;
      sQ[t] = select(exp(mphi * st), 0.0, st == 2.0);
    } else { cst = 0.0; }
  } else { cst = 0.0; }
  workgroupBarrier();

  // ---- constraints ----
  var lam = 0.0;
  var kk = 1.0; var gam = 0.0;
  var lb = vec3f(0.0);   // bending multiplier of node t (Chain.bendSolve)
  let bmOn = most(${C.bmOn}u) > 0.5;
  let sweeps = u32(most(${C.bmSweeps}u));
  let iters = u32(most(${C.iterations}u));
  // the segments that may touch this node's two segments in this substep (Chain.findPairs), as bits
  let boxOn = CP(0u, ${C.nParts}u) > 1.5;   // several ropes: their weights push each other and the ropes
  let selfOn = most(${C.selfGap}u) > 0.0 || boxOn;
  var near: array<array<u32, 8>, 2>;
  if (isSeg) { sAng[t] = wSide * wPhi; }
  if (C(${C.selfGap}u) > 0.0 && isNode && w > 0.0) {
    let skip = u32(C(${C.selfSkip}u)); 
    for (var q2 = 0u; q2 < 2u; q2++) {
      if (t + q2 < 1u || t + q2 > m) { continue; }
      let e = t + q2 - 1u;
      if (sbrk[e] > 0.5) { continue; }
      let ve = segVec(e); let le = length(ve);
      for (var j = 0u; j < m; j++) {
        if (sbrk[j] > 0.5) { continue; }
        let pj = partOf(j);
        if ((pj == pt && max(j, e) - min(j, e) < skip) || CP(pj, ${C.selfGap}u) <= 0.0) { continue; }
        let vj = segVec(j);
        let md = 2.0 * ((gp(j) - gp(e)) + (gd(j) - gd(e))) + vj - ve;
        let rc = le + length(vj) + CP(pj, ${C.selfGap}u) + C(${C.selfGap}u) + 0.02;
        if (dot(md, md) <= rc * rc) { near[q2][j / 32u] |= 1u << (j % 32u); }
      }
    }
  }
  var bx: array<u32, 8>;
  if (boxOn && isNode && li == wBoxI[pt]) {
    let c = gp(t) - vec3f(0.0, q.z + 0.5 * C(${C.diam}u), 0.0);
    for (var qp = 0u; qp < u32(CP(0u, ${C.nParts}u)); qp++) {
      if (qp == pt) { continue; }
      let n0 = u32(CP(qp, ${C.first}u)); let E = q.z + 0.5 * CP(qp, ${C.diam}u) + 0.02;
      for (var i = 0u; i < u32(CP(qp, ${C.partN}u)); i++) {
        if (i32(i) == wBoxI[qp]) { continue; }
        let j = n0 + i; let d = abs(gp(j) - c + gd(j) - gd(t));
        if (max(d.x, max(d.y, d.z)) < E) { bx[j / 32u] |= 1u << (j % 32u); }
      }
    }
  }
  workgroupBarrier();
  // overlaps the substep starts with open without a velocity: the start position moves, the
  // predicted displacement stays (Chain.selfContacts, open)
  if (selfOn) {
    var push = vec3f(0.0);
    if (isNode && w > 0.0) {
      for (var q2 = 0u; q2 < 2u; q2++) {
        for (var a = 0u; a < 8u; a++) {
          var bits = near[q2][a];
          while (bits != 0u) {
            let j = 32u * a + firstTrailingBit(bits);
            bits &= bits - 1u;
            let e = t + q2 - 1u;
            push += selfPush(min(e, j), max(e, j), t, h, true);
          }
        }
      }
      if (boxOn) { push += boxPush(t, pt, li == wBoxI[pt], bx, h, true); }
    }
    workgroupBarrier();
    if (dot(push, push) > 0.0) { putp(t, gp(t) + push); }
    workgroupBarrier();
  }
  for (var it = 0u; it < iters; it++) {
    if (it > 0u) {   // the weight's box where it is at the start of the contact pass (Chain.ground)
      // centre (Chain.boxDrop: half the side and the rope radius under the knot), half the side
      if (li == wBoxI[pt]) { wBox[pt] = vec4f(gp(t) + gd(t) - vec3f(0.0, q.z + 0.5 * C(${C.diam}u), 0.0), q.z); }
      workgroupBarrier();
    }
    if (it > 0u && isNode && w > 0.0) {   // ground, bars, the weight's box
      var dd = gd(t); let pi = gp(t); let nr = q.z;
      let isBox = li == wBoxI[pt];
      let bo = select(0.0, nr + 0.5 * C(${C.diam}u), isBox);   // a box hangs under its node (Chain.boxDrop)
      let pen = nr + bo - (pi.y + dd.y);
      if (pen > 0.0) { dd.y += pen; dd = friction(dd, vec3f(0.0, 1.0, 0.0), pen, C(${C.groundMu}u)); }
      for (var b = 0u; b < nBars; b++) {
        let o = ${C.bars}u + 8u * b;
        // in the bar's frame; a block hangs bo under its node (in y: across a bar, along a pole)
        let xi = pi + dd - vec3f(0.0, bo, 0.0);
        if (axP(xi, b) < C(o + 3u) || axP(xi, b) > C(o + 4u)) { continue; }
        let dxy = inP(xi, b) - vec2f(C(o), C(o + 1u));
        let d = max(length(dxy), 1e-9);
        let pb = C(o + 2u) + nr - d;
        if (pb <= 0.0) { continue; }
        let nn = fromP(dxy / d, 0.0, b);
        dd += nn * pb;
        dd = friction(dd, nn, pb, C(o + 5u));
      }
      // the rope stays out of the box, pushed out through its nearest face, once it has been
      // above it (Chain.boxClear)
      if (wBoxI[pt] >= 0 && !isBox) {
        let rel = pi + dd - wBox[pt].xyz;
        let bE = wBox[pt].w + 0.5 * C(${C.diam}u);
        if (rel.y > bE) { clr = 1.0; }
        let pe = vec3f(bE) - abs(rel);
        if (clr > 0.5 && pe.x > 0.0 && pe.y > 0.0 && pe.z > 0.0) { dd = pushBox(dd, rel, pe); }
      }
      // other ropes' boxes (Chain.obstacles): the rope, and this rope's own box
      let e = select(0.5 * C(${C.diam}u), nr, isBox);
      for (var j = 0u; j < ropes[rr].nOb; j++) {
        let ob = ropes[rr].ob[j];
        let rel = pi + dd - vec3f(0.0, bo, 0.0) - ob.xyz;
        let pe = vec3f(ob.w + e) - abs(rel);
        if (pe.x > 0.0 && pe.y > 0.0 && pe.z > 0.0) { dd = pushBox(dd, rel, pe); }
      }
      putd(t, dd);
    }
    workgroupBarrier();

    // bending (Chain.bendSolve): three node colours, no two nodes of a colour share a neighbour
    if (bmOn) {
      for (var sw2 = 0u; sw2 < sweeps; sw2++) {
        for (var col = 0u; col < 3u; col++) {
          if (isNode && t >= 1u && t + 1u < N && u32(li + 2) % 3u == col
              && sbrk[t - 1u] < 0.5 && sbrk[t] < 0.5) {
            let free = held == -1 && ropes[rr].boxI < 0;   // let go (-2: never held), no weight: Chain.letGo
            let onBar = wrapBend(t - 1u, segs[gk - 1u].tension, free) * wrapBend(t, segs[gk].tension, free);
            let e1 = (gp(t) - gp(t - 1u)) + (gd(t) - gd(t - 1u));
            let e2 = (gp(t + 1u) - gp(t)) + (gd(t + 1u) - gd(t));
            let l1 = length(e1); let l2 = length(e2);
            let wa = sw[t - 1u]; let wb = sw[t + 1u];
            let a = l2 / (l1 + l2); let b = l1 / (l1 + l2);
            let weff = w + a * a * wa + b * b * wb;
            if (onBar > 0.0 && l1 > 1e-9 && l2 > 1e-9 && weff > 0.0) {
              let th = atan2(length(cross(e1, e2)), dot(e1, e2));
              let lbar = 0.5 * (segs[gk - 1u].L0 + segs[gk].L0);
              let kap = th / lbar; let dia = C(${C.diam}u);
              let kd1 = C(${C.bmKdMax}u) / ${(BM_N - 1) ** 2}.0;
              let EI = select(C(${C.bmEI0}u), bendMom(kap * dia) / kap, kap * dia > kd1);
              let La = segs[gk - 1u].L0; let Lb = segs[gk].L0;
              let cc = (La + Lb) / (La * Lb);   // at the rest lengths (Chain.bendSolve)
              let K = onBar * EI / lbar * cc * cc;
              if (K > 0.0) {
                let al = 1.0 / (K * h * h);
                let Cv = a * e1 - b * e2;
                let dl = (-Cv - al * lb) / (weff + al);
                lb += dl;
                putd(t, gd(t) + w * dl);
                putd(t - 1u, gd(t - 1u) - a * wa * dl);
                putd(t + 1u, gd(t + 1u) - b * wb * dl);
                // no hairpin at one node (Chain.foldStop)
                let dMin = min(${FOLD_GAP.toFixed(3)} * dia, ${FOLD_GAP_SEG.toFixed(3)} * lbar);
                var nf = (gp(t + 1u) + gd(t + 1u)) - (gp(t - 1u) + gd(t - 1u));
                let df = length(nf);
                let ws = wa + wb;
                if (df < dMin && ws > 0.0) {
                  if (df > 1e-6 * dMin) { nf = nf / df; }
                  else {
                    let ex = e1.x; let ez = e1.z; let el = length(vec2f(ex, ez));
                    nf = select(vec3f(-ez / el, 0.0, ex / el), vec3f(1.0, 0.0, 0.0), el < 1e-12);
                  }
                  let corr = dMin - df;
                  putd(t - 1u, gd(t - 1u) - nf * (corr * wa / ws));
                  putd(t + 1u, gd(t + 1u) + nf * (corr * wb / ws));
                }
              }
            }
          }
          workgroupBarrier();
        }
      }
    }

    // the rope against itself (Chain.selfContacts): every node sums the corrections of its two
    // segments' contacts, all from the same positions
    if (selfOn) {
      var push = vec3f(0.0);
      if (isNode && w > 0.0) {
        for (var q2 = 0u; q2 < 2u; q2++) {
          for (var a = 0u; a < 8u; a++) {
            var bits = near[q2][a];
            while (bits != 0u) {
              let j = 32u * a + firstTrailingBit(bits);
              bits &= bits - 1u;
              let e = t + q2 - 1u;
              push += selfPush(min(e, j), max(e, j), t, h, false);
            }
          }
        }
        if (boxOn) { push += boxPush(t, pt, li == wBoxI[pt], bx, h, false); }
      }
      workgroupBarrier();
      if (dot(push, push) > 0.0) { putd(t, gd(t) + push); }
      workgroupBarrier();
    }

    // a stuck node does not move in its slip direction (Chain.solve), from the last geometry
    var tgo = vec3f(0.0);
    if (isNode && t >= 1u && t < m) { tgo = slipT(t, false); }
    workgroupBarrier();
    if (isNode && dot(tgo, tgo) > 0.0) { let dd = gd(t); putd(t, dd - dot(dd, tgo) * tgo); }
    workgroupBarrier();

    // rows: B, R, gamma; normals
    var act = false; var Bk = 1.0; var Rk = 0.0; var pushO = false; var dSeg = 0.0;
    var up = 0.0; var rel = 0u;   // a released row coming back (Chain.solve: up, rel)
    var capL = 0.0;   // largest pushing multiplier: Euler load of the segment; past it the row is
                      // released (Chain.solve)
    if (isSeg) {
      let len = geom(t, wSide, wBar, wPhi).x;
      let es = segs[gk].epsSet + segs[gk].creep;
      let L0 = segs[gk].L0;
      if (bmOn) { capL = 9.8696044 * C(${C.bmEI0}u) * h * h / (L0 * L0); }
      let d = len / L0 - 1.0 - es;
      dSeg = d;
      let brk = sbrk[t] > 0.5;
      act = !brk && (d > -1e-3 || lam < 0.0 || bmOn);
      // a shortened segment pushes only, back towards its start length + unbuckleSpeed h
      // (Chain.solve, unbuckleSpeed 0.1 m/s)
      pushO = bmOn && d < -1e-3 && wSide == 0.0;
      if (pushO && d < -0.5) { capL = 1e30; }   // no Euler cap under half its length
      var lTgt = L0 * (1.0 + es);
      if (bmOn && d < -1e-3 && (wSide == 0.0 || C(${C.bmEI0}u) <= ${WRAP_EI.toFixed(4)})) { lTgt = min(lTgt, len0(t, wSide, wBar, wPhi) + 0.1 * h); }
      up = L0 * (1.0 + es) - lTgt;
      gam = 0.0;
      if (!brk && act) {
        // secant at the current strain (Chain.solve): a lagged one creates energy on a
        // stiffening curve
        let dd = max(d, 1e-4);
        kk = max(withFast(gk, lawTension(gk, segs[gk].epsSet + dd)) / (dd * L0), segs[gk].k0);
        let alpha = 1.0 / (kk * h * h);
        let tauK = min(C(${C.tau}u), 1.0 / sqrt(kk * (sw[t] + sw[t + 1u] + 1e-12)));
        gam = tauK / h;
        let rate = dot(gnB(t), gd(t + 1u)) - dot(gn(t), gd(t));
        // a sliding node's ratio split over its two rows (Chain.solve: fA, fB); a stuck node's
        // part is taken off below, once all path directions are known
        Bk = (1.0 + gam) * (sw[t] / sqrt(qOf(t)) + sw[t + 1u] * sqrt(qOf(t + 1u))) + alpha;
        Rk = -(len - lTgt) - alpha * lam - gam * rate;
      }
    }
    workgroupBarrier();
    // a stuck node's inverse mass is w (1 - t t^T), t its slip direction (Chain.solve: pA, pB)
    var tA = vec3f(0.0); var tB = vec3f(0.0);
    if (isSeg) {
      tA = slipT(t, false); tB = slipT(t + 1u, false);
      let pa = dot(gn(t), tA); let pb = dot(gnB(t), tB);
      if (act && sbrk[t] < 0.5) { Bk -= (1.0 + gam) * (sw[t] / sqrt(qOf(t)) * pa * pa + sw[t + 1u] * sqrt(qOf(t + 1u)) * pb * pb); }
      sCP[t] = 0.0;
      if (t + 1u < m && sbrk[t] < 0.5 && sbrk[t + 1u] < 0.5) { sCP[t] = -sw[t + 1u] * (dot(gnB(t), gn(t + 1u)) - pb * dot(gn(t + 1u), tB)); }
    }
    workgroupBarrier();

    // active-set passes, each a direct solve of the chain
    var sol = 0.0;
    for (var ps = 0u; ps < ${ACTIVE_PASSES}u; ps++) {
      if (isSeg) {
        if (act) {
          sB[t] = Bk; sR[t] = Rk;
          // (row t-1's pull on node t is scaled by sqrt(q_t), row t+1's on node t+1 by 1 / sqrt(q_t+1))
          sA[t] = select(0.0, (1.0 + gam) * sqrt(qOf(t)) * sCP[max(t, 1u) - 1u], t > 0u);
          sC[t] = select(0.0, (1.0 + gam) / sqrt(qOf(t + 1u)) * sCP[t], t + 1u < m);
        } else { sB[t] = 1.0; sR[t] = -lam; sA[t] = 0.0; sC[t] = 0.0; }
      }
      if (t < ${MAX_PARTS}u) { flag[t] = 0u; flagS[t] = 0u; }
      workgroupBarrier();
      // parallel cyclic reduction
      for (var st = 1u; st < m; st *= 2u) {
        var a = 0.0; var bb = 1.0; var c = 0.0; var re = 0.0;
        if (isSeg) {
          a = 0.0; c = 0.0; bb = sB[t]; re = sR[t];
          if (t >= st) {
            let al = -sA[t] / sB[t - st];
            a = al * sA[t - st]; bb += al * sC[t - st]; re += al * sR[t - st];
          }
          if (t + st < m) {
            let ga = -sC[t] / sB[t + st];
            c = ga * sC[t + st]; bb += ga * sA[t + st]; re += ga * sR[t + st];
          }
        }
        workgroupBarrier();
        if (isSeg) { sA[t] = a; sB[t] = bb; sC[t] = c; sR[t] = re; }
        workgroupBarrier();
      }
      // rows not stretched are released first (Chain.solve: a stretched row pushes only through
      // a pushing neighbour, and a released row never comes back)
      var out = false;
      if (isSeg) {
        sol = sR[t] / sB[t];
        out = act && rel != 2u && (lam + sol > capL || (pushO && lam + sol < 0.0));
        if (out && dSeg <= 0.0) { flagS[pt] = 1u; }
      }
      let anyS = workgroupUniformLoad(&flagS)[pt];
      if (out && (dSeg <= 0.0 || anyS == 0u)) { act = false; rel = 1u; flag[pt] = 1u; }
      let changed = workgroupUniformLoad(&flag)[pt];
      {
        // a shortened row released because it would pull comes back if the others stretch it past
        // its rest length (Chain.solve)
        if (isSeg) { sdl[t] = sol; }
        workgroupBarrier();
        if (changed == 0u && isSeg && rel == 1u && pushO) {
          var need = Rk + up;
          if (t > 0u) { need -= (1.0 + gam) * sqrt(qOf(t)) * sCP[t - 1u] * sdl[t - 1u]; }
          if (t + 1u < m) { need -= (1.0 + gam) / sqrt(qOf(t + 1u)) * sCP[t] * sdl[t + 1u]; }
          if (lam + need / Bk < 0.0) { act = true; rel = 2u; pushO = false; Rk += up; flag[pt] = 1u; }
        }
        let more = workgroupUniformLoad(&flag);
        if (more[0] + more[1] + more[2] + more[3] == 0u) { break; }
      }
    }
    if (isSeg) {
      var dl = sol;
      if (lam + dl > capL || (pushO && lam + dl < 0.0)) { dl = -lam; }
      lam += dl;
      sdl[t] = dl;
    }
    var tg = vec3f(0.0);
    if (isNode && t >= 1u && t < m) { tg = slipT(t, false); }
    workgroupBarrier();
    if (isNode && w > 0.0) {
      var dd = gd(t); let qs = sqrt(qOf(t)); let ws = sw[t];
      if (t < m) { let e = gn(t); dd -= ws / qs * (e - dot(e, tg) * tg) * sdl[t]; }
      if (t > 0u) { let e = gnB(t - 1u); dd += ws * qs * (e - dot(e, tg) * tg) * sdl[t - 1u]; }
      putd(t, dd);
    }
    workgroupBarrier();
  }

  // ---- velocities, drag ----
  if (isNode) {
    let dd = gd(t);
    // a weight feels the drag as far as the rope holds it (Chain.damp)
    var share = 1.0;
    let nq = nodes[gi].q;
    if (nq.z > 1.01 * 0.5 * C(${C.diam}u)) {
      let Tl = select(0.0, segs[max(gk, 1u) - 1u].tension, t > 0u); let Tr = select(0.0, segs[gk].tension, t < m);
      share = min(1.0, 2.0 * max(Tl, Tr) / (nq.x * 9.81));
    }
    v = dd / h * exp(-C(${C.drag}u) * h * share);
    sA[t] = v.x; sB[t] = v.y; sC[t] = v.z;
  }
  workgroupBarrier();
  if (bmOn) {   // bending loss (Chain.damp), in the colours of the bending pass
    for (var col = 0u; col < 3u; col++) {
      if (isNode && t >= 1u && t + 1u < N && u32(li + 2) % 3u == col && sbrk[t - 1u] < 0.5 && sbrk[t] < 0.5
          && ((sBar[t - 1u] == 0 && sBar[t] == 0) || max(segs[gk - 1u].tension, segs[gk].tension) <= ${WRAP_LOSS_T.toFixed(4)})) {
        let l1 = segs[gk - 1u].L0; let l2 = segs[gk].L0;
        let a = l2 / (l1 + l2); let b = 1.0 - a; let cc = (l1 + l2) / (l1 * l2);
        let wa = sw[t - 1u]; let wb = sw[t + 1u];
        let weff = sw[t] + a * a * wa + b * b * wb;
        if (weff > 0.0) {
          let g = 1.0 / (weff + 1.0 / (${BEND_LOSS.toFixed(4)} * h * C(${C.bmEI0}u) / (0.5 * (l1 + l2)) * cc * cc));
          let v0 = vec3f(sA[t - 1u], sB[t - 1u], sC[t - 1u]); let v1 = vec3f(sA[t], sB[t], sC[t]); let v2 = vec3f(sA[t + 1u], sB[t + 1u], sC[t + 1u]);
          let l = -(a * (v1 - v0) - b * (v2 - v1)) * g;
          let n0 = v0 - a * wa * l; let n1 = v1 + sw[t] * l; let n2 = v2 - b * wb * l;
          sA[t - 1u] = n0.x; sB[t - 1u] = n0.y; sC[t - 1u] = n0.z;
          sA[t] = n1.x; sB[t] = n1.y; sC[t] = n1.z;
          sA[t + 1u] = n2.x; sB[t + 1u] = n2.y; sC[t + 1u] = n2.z;
        }
      }
      workgroupBarrier();
    }
  }
  if (isNode) {
    let dd = gd(t);
    v = vec3f(sA[t], sB[t], sC[t]);
    nodes[gi].x = vec4f(gp(t) + dd, clr);
    nodes[gi].v = vec4f(v, cst);
    nodes[gi].q = q;
  }

  // ---- final geometry: lengths, path directions, arcs ----
  var segLen = 1.0;
  if (isSeg) {
    let fg = geom(t, wSide, wBar, wPhi);
    segLen = fg.x; sArc[t] = fg.y;
  }
  workgroupBarrier();

  // ---- strength factors over bars (Chain.bend) ----
  var bf = 1.0;
  if (most(${C.bendOn}u) > 0.5 && anyBars) {
    if (isNode) {
      var an = 0.0;
      if (t > 0u && t < m && sbrk[t - 1u] < 0.5 && sbrk[t] < 0.5) {
        // turning of the path at node t: in along segment t-1, out along segment t
        an = acos(clamp(dot(gnB(t - 1u), gn(t)), -1.0, 1.0));
      }
      sAng[t] = an;
    }
    if (isSeg) {
      var ba = -1;
      if (sbrk[t] < 0.5 && wSide != 0.0 && sArc[t] > 0.0) { ba = i32(wBar); }
      else if (sbrk[t] < 0.5) {
        let pi = gp(t) + gd(t); let e3 = segVec(t);
        for (var b = 0u; b < nBars; b++) {
          let o = ${C.bars}u + 8u * b;
          let e = inP(e3, b); let ee = dot(e, e);
          let zm = axP(pi, b) + 0.5 * axP(e3, b);
          if (zm < C(o + 3u) || zm > C(o + 4u)) { continue; }
          let a = inP(pi, b) - vec2f(C(o), C(o + 1u));
          let u = select(0.0, clamp(-dot(a, e) / ee, 0.0, 1.0), ee > 1e-18);
          if (length(a + u * e) < C(o + 2u) + 0.75 * C(${C.diam}u)) { ba = i32(b); break; }
        }
      }
      sBar[t] = ba;
    }
    workgroupBarrier();
    if (isSeg && sBar[t] >= 0 && C(${C.bendOn}u) > 0.5) {
      let j = sBar[t];
      var k0 = t; var k1 = t;
      while (k0 > 0u && t - k0 < 64u && sBar[k0 - 1u] == j) { k0 -= 1u; }
      while (k1 + 1u < m && k1 - t < 64u && sBar[k1 + 1u] == j) { k1 += 1u; }
      var wrap = 0.0;
      for (var i = k0; i <= k1 + 1u; i++) { wrap += sAng[i]; }
      for (var i = k0; i <= k1; i++) { wrap += sArc[i]; }
      let e = bendEff(2.0 * C(${C.bars}u + 8u * u32(j) + 2u) / C(${C.diam}u), wrap);
      let size = pow(f32(k1 - k0 + 1u) / f32(mp1), min(1.0, 4.0 * wrap / 3.14159265) / C(${C.weibullM}u));
      bf = e * size;
    }
  }

  // ---- tension, loading history, rate, creep, breaks, table requests ----
  var cand = 0.0;   // overload ratio of a segment due to break
  if (isSeg) {
    var sg = segs[gk];
    var T = 0.0;
    if (sg.broken < 0.5) {
      T = max(0.0, -lam / (h * h));
      var eps = segLen / sg.L0 - 1.0 - sg.creep;
      let es = sg.epsSet;
      var Fl = 0.0;
      if (eps > es) { Fl = lawTension(gk, eps); }
      var F = withFast(gk, Fl);
      let em = sg.epsMax; let raw = eps;
      let gain = C(${C.relaxGain}u);
      if (eps > em) {
        if (F > T && F > sg.fMax) { eps = em + (eps - em) * max(0.0, (T - sg.fMax) / (F - sg.fMax)); }
        if (eps > em) {
          sg.epsMax = eps; sg.fMax = min(F, T); sg.epsSet = setStrain(eps);
          let dF = max(0.0, (Fl - sg.lawMax) * (eps - em) / (raw - em));
          sg.lawMax += dF; sg.relax += gain * dF;
        }
      }
      if (C(${C.timeOn}u) > 0.5) { sg.relax /= 1.0 + h / C(${C.relaxTau}u); }
      sg.kSec = max(F / (max(eps - es, 1e-4) * sg.L0), sg.k0);
      // reversals on the filtered strain, a slack segment at its set strain (Chain.updateTension)
      let ef = sg.epsF + (max(eps, sg.epsSet) - sg.epsF) * min(1.0, h / 0.01);
      sg.epsF = ef;
      let tol = C(${C.tol}u);
      if (sg.dir > 0.0) {
        if (ef > sg.epsExt) { sg.epsExt = ef; }
        else if (ef < sg.epsExt - tol) { sg.dir = -1.0; sg.epsRev = sg.epsExt; sg.epsExt = ef; }
      } else {
        if (ef < sg.epsExt) { sg.epsExt = ef; }
        else if (ef > sg.epsExt + tol) { sg.dir = 1.0; sg.epsRev = sg.epsExt; sg.epsExt = ef; }
      }
      if (C(${C.timeOn}u) > 0.5) {
        // creep once per frame (strain-hardening form: exact over the longer step; float32
        // increments per substep would vanish against the creep strain within minutes)
        if (s + 1u == S) {
          let c = max(C(${C.creepLoad}u) * T / C(${C.mbl}u) + C(${C.creepStrain}u) * max(eps, 0.0), 0.0);
          if (c > 1e-12) {
            let a = 2.302585 / c; let u = a * sg.creep;
            if (u < 60.0) {
              let z = h * f32(S) * exp(-u);   // creep += log(1 + z) / a
              sg.creep += select(log(1.0 + z), z * (1.0 - 0.5 * z), z < 1e-4) / a;
            }
          }
        }
      }
      // breaks after ~3 substeps of overload; of several due at once only the most overloaded
      // (Chain.updateTension), decided after the barrier below
      sg.bend = bf;
      sg.wAng = sArc[t];
      sg.over = select(0.0, sg.over + 1.0, T > sg.strength * bf);
      if (sg.over >= 3.0 && ropes[rr].hold <= 0.0) { cand = T / (sg.strength * bf); atomicMax(&wMaxR[pt], bitcast<u32>(cand)); }

      // tables for the new history
      let qk = C(${C.q}u); let band = C(${C.band}u);
      let fk = round(sg.epsRev * qk);
      // (a request that does not fit in the item buffer keeps the old key and comes again)
      if (fk != sg.firstKey) {
        let base = atomicAdd(&items.count[pt], NF + 1u);
        if (base + NF + 1u <= u32(C(${C.cap}u))) {
          atomicMax(&items.valid[pt], base + NF + 1u);
          sg.firstKey = fk;
          let eTop = C(${C.eTop}u);
          for (var i = 0u; i <= NF; i++) {
            let e = eTop * f32(i) / f32(NF);
            writeItem(base + i, e, e, fk / qk, 1.0, gk, i, 0.0);
          }
        }
      }
      let emN = sg.epsMax;
      let stale = sg.dir != sg.uDir || !(abs(emN - sg.uEm) <= band * 0.5) || !(abs(sg.epsRev - sg.uEr) * qk <= 0.5);
      if (stale && (sg.dir < 0.0 || eps < emN - 0.5 * band)) {
        let base = atomicAdd(&items.count[pt], NU + 1u);
        if (base + NU + 1u <= u32(C(${C.cap}u))) {
          atomicMax(&items.valid[pt], base + NU + 1u);
          sg.uEm = emN; sg.uEr = sg.epsRev; sg.uDir = sg.dir;
          let emq = round(emN / band) * band; let erq = round(sg.epsRev * qk) / qk;
          let lo = min(setStrain(emq), emq) * 0.98;
          let span = max(emq - lo, 1e-9);
          sg.uLo = lo; sg.uSpan = span;
          sg.aE = eps; sg.aF = Fl; sg.aPend = 1.0;   // the previous branch where it ends
          let eHi = C(${C.eTop}u);
          for (var i = 0u; i <= NU; i++) {
            let e = lo + span * f32(i) / f32(NU);
            writeItem(base + i, min(e, eHi), emq, erq, sg.dir, gk, NF + 1u + i, max(e - eHi, 0.0));
          }
        }
      }
    }
    // the peak counts a tension held two substeps (Chain.updateTension)
    sT[t] = min(T, sg.tension);
    sg.tension = T;
    segs[gk] = sg;
  }
  workgroupBarrier();
  // the break: the most overloaded segment goes (2: just broke, its ends part next substep); the
  // rope is relieved, so the others' overload counts start again
  let mr = atomicLoad(&wMaxR[pt]);
  if (isSeg && mr > 0u) {
    if (cand > 0.0 && bitcast<u32>(cand) == mr) { segs[gk].broken = 2.0; } else { segs[gk].over = 0.0; }
  }
  if (t == n0) {
    ropes[rr].hold = select(max(0.0, ropes[rr].hold - h), ${BREAK_HOLD.toFixed(4)}, mr > 0u);
    var pk = ropes[rr].peak;
    for (var k = n0; k < n0 + mp1; k++) { pk = max(pk, sT[k]); }
    ropes[rr].peak = pk;
    ropes[rr].s = s + 1u;
  }
}
`;

const WGSL_ARGS = /* wgsl */ `
struct Items { count: array<atomic<u32>, ${MAX_PARTS}>, valid: array<atomic<u32>, ${MAX_PARTS}> }
@group(0) @binding(0) var<storage, read_write> items: Items;
@group(0) @binding(1) var<storage, read_write> args: array<u32, ${8 * MAX_PARTS + 4}>;
@compute @workgroup_size(1)
fn main() {
  // per part 8 words: network dispatch (3), items, -, -, end of its items in the buffers, running
  // total (profiling); then the gather dispatch, for the part with the most items; last, from the CPU,
  // the item capacity per part
  var most = 0u;
  for (var q = 0u; q < ${MAX_PARTS}u; q++) {
    // requests are contiguous from 0 up to the first that did not fit: valid = end of the last fitting
    let n = atomicLoad(&items.valid[q]);
    atomicStore(&items.count[q], 0u);
    atomicStore(&items.valid[q], 0u);
    let o = 8u * q;
    args[o] = (n + BATCHu - 1u) / BATCHu; args[o + 1u] = 1u; args[o + 2u] = 1u;
    args[o + 3u] = n;
    args[o + 6u] = q * args[${8 * MAX_PARTS + 3}] + n;
    args[o + 7u] += n;
    most = max(most, n);
  }
  args[${8 * MAX_PARTS}] = (most + 63u) / 64u; args[${8 * MAX_PARTS + 1}] = 1u; args[${8 * MAX_PARTS + 2}] = 1u;
}
`;

const WGSL_GATHER = WGSL_COMMON + /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> segs: array<Seg>;
@group(0) @binding(1) var<storage, read> info: array<vec4u>;   // [0], [1] hold the counts
@group(0) @binding(2) var<storage, read> netOut: array<f32>;
@group(0) @binding(3) var<storage, read> args: array<u32, ${8 * MAX_PARTS + 4}>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  for (var q = 0u; q < u32(CP(0u, ${C.nParts}u)); q++) {
    if (id.x >= args[8u * q + 3u]) { continue; }
    pt = q;
    let i = q * args[${8 * MAX_PARTS + 3}] + id.x;
    let inf = info[2u + i];
    segs[inf.x].tab[inf.y] = max(0.0, netOut[i * ${NET_OUT}u + 1u] * C(${C.mbl}u) + C(${C.kMin}u) * bitcast<f32>(inf.z));
  }
}
`;

const ARG_WORDS = 8 * MAX_PARTS + 4;

export interface ChainGPUOptions {
  ropes: number;          // copies of the chain
  netKey: string | string[];   // rope in the model (one per part)
  family: number | number[];   // its index in the model's families
  strengths?: ArrayLike<number>[];   // N per segment, for each copy (one part); without it all copies are equally strong
  timing?: boolean;            // time the steps on the graphics card, where the device has timestamp-query
}

interface Pipes { step: GPUComputePipeline; args: GPUComputePipeline; gather: GPUComputePipeline }
// the programs are the same for all chains: compiled once per device (one network, so one batch size). It
// takes a second or two, in which the page and its pictures stand still unless prepareChainGPU did it before
const compiled = new WeakMap<GPUDevice, Pipes>();

function programs(device: GPUDevice, batch: number): [keyof Pipes, GPUComputePipelineDescriptor][] {
  const mod = (code: string) => {
    const m = device.createShaderModule({ code });
    // a shader error otherwise only shows as zeros from an invalid pipeline
    void m.getCompilationInfo().then((ci) => {
      for (const msg of ci.messages) {
        if (msg.type !== 'error') continue;
        const line = `chainGPU WGSL ${msg.lineNum}:${msg.linePos}: ${msg.message} | ${code.split('\n')[msg.lineNum - 1]?.trim()}`;
        console.error(line);
        ((globalThis as unknown as { chainGpuErrors?: string[] }).chainGpuErrors ??= []).push(line);
      }
    });
    return m;
  };
  return [
    ['step', { layout: 'auto', compute: { module: mod(WGSL_STEP), entryPoint: 'stepMain' } }],
    ['args', { layout: 'auto', compute: { module: mod(WGSL_ARGS.replace(/BATCHu/g, `${batch}u`)), entryPoint: 'main' } }],
    ['gather', { layout: 'auto', compute: { module: mod(WGSL_GATHER), entryPoint: 'main' } }],
  ];
}

/** Compiles the programs in the background; without it the first chain does, and everything waits. */
export async function prepareChainGPU(device: GPUDevice, net: RopeNetGPU) {
  const made = await Promise.all(programs(device, net.batch).map(async ([k, d]) => [k, await device.createComputePipelineAsync(d)] as const));
  if (!compiled.has(device)) compiled.set(device, Object.fromEntries(made) as unknown as Pipes);
}

/** Many copies of one CPU chain (same material, nodes, pins, weights), stepped on the GPU; or of up
 *  to MAX_PARTS different chains that touch each other (parts, 256 nodes together). */
export class ChainGPU {
  readonly device: GPUDevice;
  readonly ropes: number; readonly nodes: number; readonly segments: number;   // copies; per copy, all parts
  readonly parts: number;
  private first: number[]; private count: number[];   // each part's first node, nodes
  private net: RopeNetGPU;
  private bufs: Record<'nodes' | 'segs' | 'ropes' | 'items' | 'netIn' | 'netOut' | 'args' | 'cst', GPUBuffer>;
  private pipes: Pipes;
  private binds: { step: GPUBindGroup; args: GPUBindGroup; gather: GPUBindGroup; net: GPUBindGroup[] };
  private ropeCtrl: ArrayBuffer;
  private frame = 0;
  private cap: number;
  private strengths?: ArrayLike<number>[];
  private clock?: { set: GPUQuerySet; buf: GPUBuffer };
  private spare: GPUBuffer[] = [];   // readback buffers of readCopies not in use
  substeps: number;

  constructor(device: GPUDevice, net: RopeNetGPU, chains: Chain | Chain[], cpuNets: RopeNet | RopeNet[], opt: ChainGPUOptions) {
    const cpus = [chains].flat(), nets = [cpuNets].flat(), keys = [opt.netKey].flat(), families = [opt.family].flat();
    const P = (this.parts = cpus.length);
    this.count = cpus.map((c) => c.n);
    this.first = cpus.map((_, q) => this.count.slice(0, q).reduce((a, b) => a + b, 0));
    this.mass = cpus.flatMap((c) => [...c.mass]);
    const R = (this.ropes = opt.ropes), N = (this.nodes = this.first[P - 1] + this.count[P - 1]), m = (this.segments = N - 1);
    if (P > MAX_PARTS || N > CHAIN_MAX_NODES) throw new Error(`chainGPU: at most ${MAX_PARTS} ropes with ${CHAIN_MAX_NODES} nodes together`);
    this.device = device; this.net = net;
    this.substeps = cpus[0].substeps;
    if (cpus.some((c) => c.substeps !== this.substeps || c.iterations !== cpus[0].iterations || c.bendOn !== cpus[0].bendOn || c.bendSweeps !== cpus[0].bendSweeps)) throw new Error('chainGPU: ropes with different steps');
    const consts = new Float32Array(N_CONST * MAX_PARTS);
    const nodeData = new Float32Array(R * N * NODE_FLOATS);
    const segData = new Float32Array(R * m * SEG_FLOATS);
    if (opt.timing && device.features.has('timestamp-query')) {
      this.clock = { set: device.createQuerySet({ type: 'timestamp', count: 2 }),
        buf: device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }) };
    }
    this.strengths = opt.strengths;
    cpus.forEach((cpu, q) => this.setUp(cpu, nets[q], families[q], q, consts.subarray(q * N_CONST, (q + 1) * N_CONST), nodeData, segData));
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const mk = (size: number, usage = storage) => device.createBuffer({ size: Math.max(16, size), usage });
    // item capacity: every segment of 16 ropes rebuilding both tables at once, at most 2^17
    // (12 MB of inputs); more requests wait for the next substep
    const maxItems = Math.min(R, 16) * m * (NF + 1 + NU + 1);
    this.cap = Math.min(maxItems, 1 << 17);
    for (let q = 0; q < MAX_PARTS; q++) consts[q * N_CONST + C.cap] = this.cap;
    this.bufs = {
      nodes: mk(nodeData.byteLength), segs: mk(segData.byteLength), ropes: mk(R * P * ROPE_WORDS * 4),
      items: mk(32 + P * this.cap * 16), netIn: mk(P * this.cap * NIN * 4), netOut: mk(P * this.cap * NET_OUT * 4),
      args: mk(ARG_WORDS * 4, storage | GPUBufferUsage.INDIRECT), cst: mk(4 * N_CONST * MAX_PARTS, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC),
    };
    device.queue.writeBuffer(this.bufs.nodes, 0, nodeData);
    device.queue.writeBuffer(this.bufs.segs, 0, segData);
    device.queue.writeBuffer(this.bufs.cst, 0, consts);
    device.queue.writeBuffer(this.bufs.args, 4 * (ARG_WORDS - 1), new Uint32Array([this.cap]));
    this.ropeCtrl = new ArrayBuffer(R * P * ROPE_WORDS * 4);
    const ri = new Int32Array(this.ropeCtrl);
    for (let e = 0; e < R * P; e++) { ri[e * ROPE_WORDS + 1] = -2; ri[e * ROPE_WORDS + 7] = cpus[e % P].boxNode; }   // nobody has held the rope yet; the box
    device.queue.writeBuffer(this.bufs.ropes, 0, this.ropeCtrl);

    let pipes = compiled.get(device);
    if (!pipes) {
      pipes = Object.fromEntries(programs(device, net.batch).map(([k, d]) => [k, device.createComputePipeline(d)])) as unknown as Pipes;
      compiled.set(device, pipes);
    }
    this.pipes = pipes;
    const b = this.bufs;
    const bg = (p: GPUComputePipeline, list: GPUBuffer[], at: number[] = list.map((_, i) => i)) => device.createBindGroup({
      layout: p.getBindGroupLayout(0), entries: list.map((buffer, i) => ({ binding: at[i], resource: { buffer } })),
    });
    this.binds = {
      step: bg(this.pipes.step, [b.nodes, b.segs, b.ropes, b.items, b.netIn, b.cst]),
      args: bg(this.pipes.args, [b.items, b.args]),
      gather: bg(this.pipes.gather, [b.segs, b.items, b.netOut, b.args, b.cst], [0, 1, 2, 3, 5]),
      net: keys.map((key, q) => net.bind(key, b.netIn, b.netOut, { buffer: b.args, countAt: 8 * q + 6 }, q * this.cap)),
    };
  }

  // constants, nodes and segments of one part in every copy
  private setUp(cpu: Chain, cpuNet: RopeNet, family: number, part: number, c: Float32Array, nodeData: Float32Array, segData: Float32Array) {
    if (!cpu.mat.branch || !cpu.mat.setStrain) throw new Error('chainGPU: learned materials only');
    const mat = cpu.mat, info = cpuNet.info, R = this.ropes, N = this.nodes, m = this.segments, n0 = this.first[part];
    // constants
    const ref = info.ref, eTop = info.eps_train_max;
    c[C.mbl] = info.mbl; c[C.ref] = ref; c[C.eTop] = eTop; c[C.band] = 2e-3 * ref; c[C.q] = 64 / ref;
    c[C.kMin] = 0.5 * info.mbl / ref; c[C.tol] = mat.reversalTol ?? 2e-4;
    c[C.tau] = cpu.tau; c[C.drag] = cpu.drag; c[C.massScale] = cpu.massScale; c[C.massRelax] = cpu.massRelax;
    c[C.groundMu] = cpu.groundFriction; c[C.iterations] = cpu.iterations; c[C.breakJ] = cpu.breakSeed * mat.mu;
    c[C.selfGap] = cpu.selfGap; c[C.selfSkip] = cpu.selfSkip();
    const te = mat.time;
    c[C.timeOn] = te ? 1 : 0;
    if (te) { c[C.relaxGain] = te.relaxGain; c[C.relaxTau] = te.relaxTau; c[C.creepLoad] = te.creepLoad; c[C.creepStrain] = te.creepStrain; }
    c[C.g] = 9.81; c[C.family] = family; c[C.nNodes] = N; c[C.nRopes] = R;
    c[C.nParts] = this.parts; c[C.first] = n0; c[C.partN] = cpu.n; c.set(this.first, C.starts);
    c[C.handK] = cpu.handStiffness; c[C.handMax] = cpu.handMaxForce;
    c[C.setNT] = 64; c[C.sMax] = eTop;
    for (let i = 0; i <= 64; i++) c[C.setTab + i] = mat.setStrain(eTop * i / 64);
    const st = info.set_table;
    if (st.values.length > 64) throw new Error('chainGPU: set table too long');
    c[C.setStep] = st.step; c[C.setN] = st.values.length;
    st.values.forEach((v, i) => { c[C.setExp + i] = v; });
    if (cpu.bars.length > 8) throw new Error('chainGPU: at most 8 bars');
    c[C.nBars] = cpu.bars.length;
    cpu.bars.forEach((b, i) => { c.set([b.x, b.y, b.r, b.z0, b.z1, b.mu, b.vertical ? 1 : 0], C.bars + 8 * i); });
    c[C.diam] = mat.diameter; c[C.weibullM] = mat.weibullM;
    if (mat.bendEff) {
      if (mat.bendEff.length !== BEND_N) throw new Error(`chainGPU: bendEff needs ${BEND_N} values`);
      c[C.bendOn] = 1; c.set(mat.bendEff, C.bendTab);
    }
    if (cpu.bendOn) {
      const t = mat.bendM!;
      if (t.M.length !== BM_N) throw new Error(`chainGPU: bendM needs ${BM_N} values`);
      const kd1 = t.kdMax / (BM_N - 1) ** 2;
      c[C.bmOn] = 1; c[C.bmKdMax] = t.kdMax; c[C.bmEI0] = t.M[1] / (kd1 / mat.diameter);
      c[C.bmSweeps] = cpu.bendSweeps; c.set(t.M, C.bmTab);
    }

    // first-loading table at reversal strain 0, on the CPU (the GPU builds the later ones)
    const first = new Float32Array(NF + 1);
    const branch = mat.branch!;
    for (let i = 0; i <= NF; i++) { const e = eTop * i / NF; first[i] = branch(e, e, 0, 1); }
    // stiffness floor, as in Chain
    const k1 = stiffnessFloor(mat);

    for (let r = 0; r < R; r++) {
      for (let i = 0; i < cpu.n; i++) {
        const o = (r * N + n0 + i) * NODE_FLOATS;
        nodeData.set([cpu.x[3 * i], cpu.x[3 * i + 1], cpu.x[3 * i + 2], 0, cpu.v[3 * i], cpu.v[3 * i + 1], cpu.v[3 * i + 2], 0,
          cpu.mass[i], cpu.mass[i], cpu.nodeR[i], cpu.pinned[i]], o);
      }
      for (let k = 0; k < cpu.n - 1; k++) {
        const o = (r * m + n0 + k) * SEG_FLOATS;
        const k0 = k1 / cpu.L0[k];
        // L0 epsMax epsSet fMax kSec k0 epsF epsExt - dir epsRev relax lawMax - creep tension
        // strength broken over firstKey uEm uEr uDir uLo uSpan - aE aF aDa aD1 aPend bend
        // wSide wBar wPhi wAng
        segData.set([cpu.L0[k], 0, 0, 0, k0, k0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
          (this.strengths?.[r] ?? cpu.strength)[k], 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
          cpu.wrapSide[k], cpu.wrapBar[k], cpu.wrapPhi[k], cpu.wrapAng[k]], o);
        segData.set(first, o + 36);
      }
      if (part + 1 < this.parts) {   // the broken segment to the next part: L0, kSec, k0, strength, broken, bend
        const o = (r * m + n0 + cpu.n - 1) * SEG_FLOATS;
        for (const w of [0, 4, 5, 16, 17, 31]) segData[o + w] = 1;
      }
    }
  }

  /** The hand (a capped spring, as Chain's) holds node `node` of every rope and pulls it to
   *  `target`, or lets go (node < 0); `grab`: a new hold, the hand starts at the target. */
  hold(node: number, target?: number[], grab = false, part = 0) {
    const f = new Float32Array(this.ropeCtrl), i = new Int32Array(this.ropeCtrl);
    for (const o of this.entries(part)) {
      if (node >= 0 || i[o + 1] !== -2) i[o + 1] = node;   // -1: let go
      if (target) f.set(target, o + 2);
      if (target && grab) f.set(target, o + 16);
    }
  }

  // word offsets of a part's control block in every copy
  private mass: number[];                       // of every node, as last sent
  private stepped = new Map<number, number>();  // masses at the last step of the nodes changed since
  private entries(part: number) { return Array.from({ length: this.ropes }, (_, r) => (r * this.parts + part) * ROPE_WORDS); }

  private all() { return Array.from({ length: this.ropes }, (_, r) => r); }

  /** Mass (kg), contact radius and pin flag of node i in every rope, or in the given copies (the effective mass restarts
   *  at the mass). What is added to the mass comes at rest (Chain.hang): the effective mass is sent
   *  as minus the mass at the last step, and the kernel slows the node by the ratio. */
  setNode(i: number, mass: number, radius: number, pinned: boolean, part = 0, copies = this.all()) {
    const n = this.first[part] + i, was = this.stepped.get(n) ?? this.mass[n];
    this.stepped.set(n, was); this.mass[n] = mass;
    const q = new Float32Array([mass, mass > was ? -was : mass, radius, pinned ? 1 : 0]);
    for (const r of copies) this.device.queue.writeBuffer(this.bufs.nodes, ((r * this.nodes + this.first[part] + i) * NODE_FLOATS + 8) * 4, q);
  }

  /** The node a weight's box hangs on in every rope (Chain.boxNode, -1: none), from the next step. */
  setBox(i: number, part = 0) {
    const ri = new Int32Array(this.ropeCtrl);
    for (const o of this.entries(part)) ri[o + 7] = i;
  }

  /** Puts the nodes of every rope (or of the given copies) at x (3 per node), at rest, and starts the rope peaks again;
   *  the segments keep their loading history (as Chain.place). */
  place(x: ArrayLike<number>, part = 0, copies = this.all()) {
    const q = new Float32Array(8), zero = new Float32Array(1);
    for (const r of copies) {
      for (let i = 0; i < this.count[part]; i++) {
        q[0] = x[3 * i]; q[1] = x[3 * i + 1]; q[2] = x[3 * i + 2];
        this.device.queue.writeBuffer(this.bufs.nodes, (r * this.nodes + this.first[part] + i) * NODE_FLOATS * 4, q);
      }
      this.device.queue.writeBuffer(this.bufs.ropes, ((r * this.parts + part) * ROPE_WORDS + 11) * 4, zero);
    }
  }

  /** Boxes every rope keeps out of as out of walls (Chain.obstacles: centre, half side; at most
   *  MAX_OB), sent with the next step. The weights of ropes in one workgroup need none (boxPush). */
  setObstacles(ob: number[], part = 0) {
    const f = new Float32Array(this.ropeCtrl), u = new Uint32Array(this.ropeCtrl);
    const n = Math.min(MAX_OB, Math.floor(ob.length / 4));
    for (const o of this.entries(part)) {
      u[o + 20] = n;
      for (let j = 0; j < 4 * n; j++) f[o + 24 + j] = ob[j];
    }
  }

  /** Strength (N) of segment k in every rope (a cut). */
  setStrength(k: number, s: number, part = 0) {
    const q = new Float32Array([s]);
    for (let r = 0; r < this.ropes; r++) this.device.queue.writeBuffer(this.bufs.segs, ((r * this.segments + this.first[part] + k) * SEG_FLOATS + 16) * 4, q);
  }

  /** Advances all ropes by dt (this.substeps substeps): one submission. */
  step(dt: number, nth = 0, of = 1) {
    const R = this.ropes, S = this.substeps, h = dt / S;
    this.frame++;
    this.stepped.clear();
    const u = new Uint32Array(this.ropeCtrl), f = new Float32Array(this.ropeCtrl);
    const E = R * this.parts;
    for (let r = 0; r < E; r++) { u[r * ROPE_WORDS] = this.frame; u[r * ROPE_WORDS + 5] = S; f[r * ROPE_WORDS + 6] = h; }
    // only the CPU-owned words of each rope (the first 8 and the hand start, 16..19); the hand
    // moves from where it was at the end of the last frame
    for (let r = 0; r < E; r++) {
      this.device.queue.writeBuffer(this.bufs.ropes, r * ROPE_WORDS * 4, this.ropeCtrl, r * ROPE_WORDS * 4, 32);
      this.device.queue.writeBuffer(this.bufs.ropes, (r * ROPE_WORDS + 16) * 4, this.ropeCtrl, (r * ROPE_WORDS + 16) * 4, 16);
      this.device.queue.writeBuffer(this.bufs.ropes, (r * ROPE_WORDS + 20) * 4, this.ropeCtrl, (r * ROPE_WORDS + 20) * 4, (4 + 4 * MAX_OB) * 4);
      f.copyWithin(r * ROPE_WORDS + 16, r * ROPE_WORDS + 2, r * ROPE_WORDS + 5);
    }
    const enc = this.device.createCommandEncoder();
    // (the nth of `of` steps in a row: timed from the start of the first to the end of the last)
    const first = nth === 0, last = nth === of - 1;
    const pass = enc.beginComputePass(this.clock && (first || last) ? { timestampWrites: { querySet: this.clock.set,
      ...(first && { beginningOfPassWriteIndex: 0 }), ...(last && { endOfPassWriteIndex: 1 }) } } : undefined);
    for (let s = 0; s < S; s++) {
      pass.setPipeline(this.pipes.step); pass.setBindGroup(0, this.binds.step); pass.dispatchWorkgroups(R);
      pass.setPipeline(this.pipes.args); pass.setBindGroup(0, this.binds.args); pass.dispatchWorkgroups(1);
      this.binds.net.forEach((b, q) => this.net.encodeIndirect(pass, b, this.bufs.args, 32 * q));
      pass.setPipeline(this.pipes.gather); pass.setBindGroup(0, this.binds.gather); pass.dispatchWorkgroupsIndirect(this.bufs.args, 32 * MAX_PARTS);
    }
    pass.end();
    if (this.clock && last) enc.resolveQuerySet(this.clock.set, 0, 2, this.clock.buf, 0);
    this.device.queue.submit([enc.finish()]);
  }

  /** What a picture of all copies needs (one part each): positions, tensions, broken segments and peaks, copy
   *  after copy; ms: the time the graphics card took for the last step, or steps in a row (NaN where it cannot be timed). */
  async readCopies() {
    const R = this.ropes, N = this.nodes, m = this.segments, W = ROPE_WORDS * this.parts;
    const nb = R * N * NODE_FLOATS * 4, sb = R * m * SEG_FLOATS * 4, rb = R * W * 4;
    const rd = this.spare.pop() ?? this.device.createBuffer({ size: nb + sb + rb + 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.bufs.nodes, 0, rd, 0, nb);
    enc.copyBufferToBuffer(this.bufs.segs, 0, rd, nb, sb);
    enc.copyBufferToBuffer(this.bufs.ropes, 0, rd, nb + sb, rb);
    if (this.clock) enc.copyBufferToBuffer(this.clock.buf, 0, rd, nb + sb + rb, 16);
    this.device.queue.submit([enc.finish()]);
    await rd.mapAsync(GPUMapMode.READ);
    const map = rd.getMappedRange(), all = new Float32Array(map, 0, (nb + sb + rb) / 4), s0 = nb / 4, r0 = (nb + sb) / 4;
    const x = new Float32Array(3 * R * N), tension = new Float32Array(R * m), broken = new Uint8Array(R * m), peak = new Float32Array(R);
    for (let i = 0; i < R * N; i++) for (let d = 0; d < 3; d++) x[3 * i + d] = all[i * NODE_FLOATS + d];
    for (let k = 0; k < R * m; k++) { tension[k] = all[s0 + k * SEG_FLOATS + 15]; broken[k] = all[s0 + k * SEG_FLOATS + 17] > 0 ? 1 : 0; }
    for (let r = 0; r < R; r++) peak[r] = all[r0 + r * W + 11];
    let ms = NaN;
    if (this.clock) { const [a, b] = new BigUint64Array(map.slice(nb + sb + rb, nb + sb + rb + 16)); ms = Number(b - a) / 1e6; }
    rd.unmap();
    if (this.spare.length < 4 && !this.gone) this.spare.push(rd); else rd.destroy();
    return { x, tension, broken, peak, ms };
  }

  /** Reads back node positions (x, y, z per node), segment tensions and rope peaks. */
  async read(rope = 0, part = 0) { return (await this.readAll(rope))[part]; }

  /** The same for every part of one copy, from one readback. */
  async readAll(rope = 0) {
    const N = this.nodes, m = this.segments, P = this.parts;
    const nb = N * NODE_FLOATS * 4, sb = m * SEG_FLOATS * 4, rb = P * ROPE_WORDS * 4;
    const rd = this.device.createBuffer({ size: nb + sb + rb + ARG_WORDS * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.bufs.nodes, rope * nb, rd, 0, nb);
    enc.copyBufferToBuffer(this.bufs.segs, rope * sb, rd, nb, sb);
    enc.copyBufferToBuffer(this.bufs.ropes, rope * rb, rd, nb + sb, rb);
    enc.copyBufferToBuffer(this.bufs.args, 0, rd, nb + sb + rb, ARG_WORDS * 4);
    this.device.queue.submit([enc.finish()]);
    await rd.mapAsync(GPUMapMode.READ);
    const all = new Float32Array(rd.getMappedRange().slice(0));
    rd.unmap(); rd.destroy();
    const args = new Uint32Array(all.buffer, nb + sb + rb, ARG_WORDS);
    return this.count.map((n, part) => {
      const x = new Float64Array(3 * n), tension = new Float64Array(n - 1), broken = new Uint8Array(n - 1), creep = new Float64Array(n - 1);
      const bend = new Float64Array(n - 1);
      const n0 = this.first[part] * NODE_FLOATS, s0 = N * NODE_FLOATS + this.first[part] * SEG_FLOATS;
      for (let i = 0; i < n; i++) for (let d = 0; d < 3; d++) x[3 * i + d] = all[n0 + i * NODE_FLOATS + d];
      for (let k = 0; k < n - 1; k++) {
        const o = s0 + k * SEG_FLOATS;
        tension[k] = all[o + 15]; broken[k] = all[o + 17]; creep[k] = all[o + 14];
        bend[k] = all[o + 31];
      }
      const ro = N * NODE_FLOATS + m * SEG_FLOATS + part * ROPE_WORDS;
      const seg = (k: number) => all.slice(s0 + k * SEG_FLOATS, s0 + (k + 1) * SEG_FLOATS);
      return { x, tension, broken, creep, bend, time: all[ro + 8], peak: all[ro + 11], itemsTotal: args[8 * part + 7], seg };
    });
  }

  private gone = false;
  destroy() {
    this.gone = true;
    for (const b of [...Object.values(this.bufs), ...this.spare]) b.destroy();
    this.clock?.set.destroy(); this.clock?.buf.destroy();
  }
}
