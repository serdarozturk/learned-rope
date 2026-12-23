// Start shape of a drop: the rope tied at the anchor, hanging straight down, a half turn of
// radius rT (in the y-z plane) and back up to the weight, which sits `fall` above the point
// where the rope comes taut. Released, the weight falls freely for `fall` and the rope of length L
// catches it (fall factor fall / L), the way a drop-test rig or a climber's slack rope does.
// The two legs hang `side` apart in x: with the whole loop in one plane the falling loop met the
// rope above the weight head on, and since a rope no longer passes through itself it hooked there.
export function dropShape(x0: number, top: number, L: number, fall: number, n: number, rT = 0.03, side = 0.04) {
  const turn = Math.hypot(Math.PI * rT, side);
  if (fall < turn) throw new Error(`fall ${fall} m shorter than the turn of the rope (${turn.toFixed(3)} m)`);
  const d2 = (fall - turn) / 2, d1 = L - turn - d2;   // down leg, up leg
  const at = (t: number): number[] => {
    if (t <= d1) return [x0, top - t, 0];
    if (t <= d1 + turn) {
      const u = (t - d1) / turn, phi = Math.PI * u;
      return [x0 + side * u, top - d1 - rT * Math.sin(phi), rT - rT * Math.cos(phi)];
    }
    return [x0 + side, top - d1 + (t - d1 - turn), 2 * rT];
  };
  return Array.from({ length: n }, (_, i) => at((L * i) / (n - 1)));
}
