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
  el.title = 'Sahne: ekrana saniyede çizilen görüntü. İp: ip fiziğinin saniyede hesaplanan adımı; kopma ve çarpma milisaniyeler sürdüğü için görüntüden çok daha sık hesaplanır. ms: 24 adımın hesap süresi; bungee\'de atlayanın vücudu da içinde ve hesap birkaç saniye önden gider. Çözünürlük: bilgisayar yetişemeyince görüntü daha az noktayla çizilir; ip hesabı değişmez.';
  let frames = 0, since = performance.now();
  return () => {
    frames++;
    const now = performance.now(), s = (now - since) / 1000;
    if (s < 0.5) return;
    if (perf.where !== 'işlemci') perf.timed = 0;    // a time left over from the scene before
    const rope = perf.steps > 0
      ? `<span>İp <b>${Math.round(perf.steps / s / 10) * 10}</b> adım/sn</span><span>${perf.where}${perf.timed ? ` <b>${num(perf.ms / perf.timed)}</b> ms` : ''}</span>` : '';
    el.innerHTML = `<span>Sahne <b>${Math.round(frames / s)}</b> fps</span>${perf.scale < 1 ? `<span>Çözünürlük <b>%${Math.round(100 * perf.scale)}</b></span>` : ''}${rope}`;
    perf.steps = perf.ms = perf.timed = 0;
    frames = 0; since = now;
  };
}
