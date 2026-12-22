// Bungee jump: geometry and set-up shared by the demo scene (demo/bungee/) and its CPU check
// (tools/bungee_scene.ts).
//
// The cord is a bundle of n parallel 8 mm shock cords. Parallel cords stretch alike and share the
// load, so ONE cord is simulated with 1/n of the jumper's mass at its end; forces are n times its
// tension. That is exact as long as the bundle hangs in air (no contact on the bundle).
//
// Axes: y up from the water, x out from the bridge (the way the jumper leaps), z along the bridge.
import type { Chain } from './chain';

export const BUNGEE = {
  length: 15,                        // m, unstretched cord
  nodes: 81,
  deckY: 50,                         // m, top of the jump platform above the water; its edge is x = 0
  anchor: [0.10, 49.55, -0.9],       // on the edge beam of the platform
  ring: [0.14, 49.96, 0],            // the cord's end: a ring on a short sling from the ankle cuffs, over the edge
  height: 1.80,                      // m, the jumper
  com: 0.95,                         // m, ankle to centre of mass, arms spread
  hold: 1.6,                         // s on the platform before the leap
  push: 0.38,                        // s of the push-off
  leap: [1.7, 1.1],                  // m/s at take-off: out, up
} as const;

/** Cord bundles by body weight: the most a bundle is offered for keeps its largest stretch inside
 *  the learned cord's trained range (140 %), see tools/bungee_scene.ts. */
export const BUNDLES = [
  { cords: 30, label: 'hafif', maxKg: 60 },
  { cords: 40, label: 'orta', maxKg: 80 },
  { cords: 55, label: 'ağır', maxKg: 110 },
];

/** Hanging loop (catenary) of rope length L between two points, n nodes evenly along it. */
export function catenary(a: readonly number[], b: readonly number[], L: number, n: number): number[][] {
  const w = Math.hypot(b[0] - a[0], b[2] - a[2]), dy = b[1] - a[1];
  const ex = (b[0] - a[0]) / w, ez = (b[2] - a[2]) / w;
  // y = c cosh((s - s0) / c) + y0;  sqrt(L^2 - dy^2) = 2 c sinh(w / 2c)
  const q = Math.sqrt(L * L - dy * dy);
  let lo = w / 400, hi = 100 * w;      // c, sinh(w / 2c) falls with c
  for (let i = 0; i < 80; i++) {
    const c = Math.sqrt(lo * hi);
    if (2 * c * Math.sinh(w / (2 * c)) > q) lo = c; else hi = c;
  }
  const c = Math.sqrt(lo * hi), s0 = w / 2 - c * Math.atanh(dy / L);
  const S0 = c * Math.sinh(-s0 / c), y0 = a[1] - c * Math.cosh(-s0 / c);
  return Array.from({ length: n }, (_, i) => {
    const s = s0 + c * Math.asinh((S0 + (L * i) / (n - 1)) / c);
    return [a[0] + ex * s, y0 + c * Math.cosh((s - s0) / c), a[2] + ez * s];
  });
}

export const bungeeStart = () => catenary(BUNGEE.anchor, BUNGEE.ring, BUNGEE.length, BUNGEE.nodes);

/** The jumper's share on the cord's end: a point mass (no box, no contact), held by the
 *  hand mechanism made rigid until the leap is over. Call before a GPU chain is built from it. */
export function rigBungee(c: Chain, kg: number, cords: number) {
  const e = c.n - 1;
  c.pin(0);
  c.extraMass.set(e, kg / cords);
  c.updateMasses();
  c.handStiffness = 1e8; c.handMaxForce = 1e9;
}

/** The ring t s after the push-off starts: a smooth push that ends at the leap speed. */
export function leapPath(t: number): number[] {
  const { ring, push, leap } = BUNGEE;
  const u = Math.min(Math.max(t / push, 0), 1);
  // speed = leap * u^2 (3 - 2u): its integral is push * leap * (u^3 - u^4 / 2)
  const s = push * (u ** 3 - 0.5 * u ** 4);
  return [ring[0] + leap[0] * s, ring[1] + leap[1] * s, ring[2]];
}
