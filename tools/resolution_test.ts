// The automatic resolution (demo/resolution.ts) on simulated machines: a picture costs a fixed time
// plus a time per pixel, and appears at the display's next refresh. Prints the resolution over time.
//   node bundle.mjs
import { AutoResolution } from '../demo/resolution';

// name, display refresh (Hz), fixed ms, ms for all pixels at full resolution, pixel ratio, expected share
const CASES: [string, number, number, number, number, (s: number) => boolean][] = [
  ['fast machine, 60 Hz', 60, 2, 3, 1, (s) => s === 1],
  ['fast machine, 144 Hz', 144, 1, 2, 1, (s) => s === 1],
  ['browser held at 30 Hz', 30, 2, 3, 1, (s) => s === 1],
  ['busy processor', 60, 30, 2, 2, (s) => s === 1],
  ['retina, 20 ms of pixels', 60, 2, 20, 2, (s) => s === 0.7 || s === 0.85],
  ['retina, 28 ms of pixels', 60, 2, 28, 2, (s) => s === 0.7],
  ['retina, 45 ms of pixels', 60, 2, 45, 2, (s) => s === 0.55],
  ['very slow, 120 ms of pixels', 60, 5, 120, 2, (s) => s === 0.55],
  ['ordinary display, slow', 60, 2, 28, 1, (s) => s === 0.7],
];
let bad = 0;
for (const [name, hz, fixed, px, ratio, ok] of CASES) {
  let r = ratio, t = 0, n = 0; const log: string[] = [];
  const a = new AutoResolution(() => ratio, (q) => { r = q; log.push(`${(t / 1000).toFixed(1)} s ${(q / ratio).toFixed(2)}`); });
  a.restart(0);
  while (t < 60000) {
    const cost = fixed + px * (r / ratio) ** 2 * (1 + 0.05 * Math.sin(n++)), T = 1000 / hz;
    t += Math.max(1, Math.ceil(cost / T - 1e-9)) * T;
    if (n % 400 === 0) t += 400;   // a hitch now and then
    a.frame(t);
  }
  const good = ok(a.scale) && log.length < 8;
  if (!good) bad++;
  console.log(`${good ? 'ok ' : 'BAD'} ${name.padEnd(28)} ends at ${a.scale}  (${log.join(', ') || 'never changed'})`);
}
process.exit(bad ? 1 : 0);
