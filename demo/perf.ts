// The speed readout in the header: pictures per second, and the rope solver's steps per second. The
// scenes add up what they did; the readout empties the sums twice a second.
import { num } from './ui';

export const perf = {
  steps: 0,           // solver steps (substeps) shown since the last reading
  ms: 0, timed: 0,    // time spent computing, over `timed` chain steps of 24 substeps (0: not measured, as on the GPU)
  where: '',          // where the rope is computed
  scale: 1,           // drawing resolution, share of the full one per side (resolution.ts)
};

export function speedReadout(el: HTMLElement) {
  el.title = 'Scene: pictures drawn per second. Rope: steps of the rope physics per second; breaks and impacts last milliseconds, so it is computed far more often than it is drawn. ms: time to compute 24 steps; in the bungee jump this includes the jumper\'s body, and it runs a few seconds ahead. Resolution: on a computer that cannot keep up the picture is drawn with fewer pixels; the rope physics does not change.';
  let frames = 0, since = performance.now();
  return () => {
    frames++;
    const now = performance.now(), s = (now - since) / 1000;
    if (s < 0.5) return;
    if (perf.where !== 'CPU') perf.timed = 0;    // a time left over from the scene before
    const rope = perf.steps > 0
      ? `<span>Rope <b>${Math.round(perf.steps / s / 10) * 10}</b> steps/s</span><span>${perf.where}${perf.timed ? ` <b>${num(perf.ms / perf.timed)}</b> ms` : ''}</span>` : '';
    el.innerHTML = `<span>Scene <b>${Math.round(frames / s)}</b> fps</span>${perf.scale < 1 ? `<span>Resolution <b>${Math.round(100 * perf.scale)}%</b></span>` : ''}${rope}`;
    perf.steps = perf.ms = perf.timed = 0;
    frames = 0; since = now;
  };
}
