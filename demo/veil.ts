// The cover over the picture while a scene is made ready (index.html, ui.css). A page starts covered; the
// menu and the panel stay in reach. What moves on it is drawn by the browser's compositor, so it keeps
// moving while the page is busy.
import { FIBRE, LABELS } from './labels';

const FADE = 150;         // ms until it covers (ui.css)
const el = document.getElementById('veil')!, word = el.querySelector('span')!;
let on = true, full = Promise.resolve();

export const veil = {
  get on() { return on; },
  /** Covers the picture under the name of the scene to come; resolves when nothing shows through. */
  cover(key: string) {
    word.textContent = [...LABELS, FIBRE].find((l) => l.key === key)?.title ?? '';
    if (!on) {
      on = true;
      el.classList.remove('up');
      full = new Promise((r) => setTimeout(r, FADE + 20));
    }
    return full;
  },
  lift() {
    if (!on) return;
    on = false;
    el.classList.add('up');
    dispatchEvent(new Event('sceneshown'));
  },
};
