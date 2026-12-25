// One rope of the wall scene, the same for both computers of it (engines.ts) and the check on the
// command line (tools/wall_test.ts): 1 m of rope with a weight held above the point where it comes
// taut, as in the drop scene. Ropes of one wall differ only in the seed of their random strength.
//
// 31 nodes: the peaks of nylon and polyester are within 1 % of those with 41 (81 kg and more, four
// drops); steel's wander by some 10 % with either (tools/wall_test.ts).
import { Chain, G } from '../rope/chain';
import { dropShape } from '../rope/dropShape';
import type { RopeMaterial } from '../rope/materials';

export const WALL = { nodes: 31, length: 1.0, fall: 0.5, top: 3.2 };
export const WALL_DT = 1 / 240;        // s, as in the drop scene; the catch needs it. Shown 4 times slower that is one a picture
export const wallStart = () => dropShape(0, WALL.top, WALL.length, WALL.fall, WALL.nodes);
export const drawnRadius = (mat: RopeMaterial) => Math.max(mat.diameter, 0.006);   // as in the other scenes

/** The rope at the moment it comes taut, its weight falling: for a trial of the catch alone. */
export function tautRope(mat: RopeMaterial, kg: number, seed: number) {
  const n = WALL.nodes, c = new Chain(mat, Array.from({ length: n }, (_, i) => [0, WALL.top - WALL.length * i / (n - 1), 0]), seed);
  c.selfGap = 2 * drawnRadius(mat);
  c.pin(0); c.hang(n - 1, kg);
  for (let i = 0; i < n; i++) c.v[3 * i + 1] = -Math.sqrt(2 * G * WALL.fall) * i / (n - 1);
  return c;
}

export function wallRope(mat: RopeMaterial, kg: number, seed: number) {
  const c = new Chain(mat, wallStart(), seed);
  c.selfGap = 2 * drawnRadius(mat);
  c.pin(0); c.pin(WALL.nodes - 1); c.hang(WALL.nodes - 1, kg);
  return c;
}
