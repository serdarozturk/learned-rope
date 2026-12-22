// Where to go: the bungee jump is the demo; the rope laboratory holds the test scenes behind it, down
// to the fibre-level simulation. The place is the URL hash: none (bungee), a scene's key, `tensile`.
import { FIBRE, LABELS } from './labels';
import { sceneMenu } from './ui';

export interface Nav { set(key: string): void }

/** The key in the URL; '' where there is none or an unknown one. */
export const hashKey = () => {
  const k = location.hash.slice(1);
  return k === FIBRE.key || LABELS.some((l) => l.key === k) ? k : '';
};

export function navigation(hud: HTMLElement): Nav {
  hud.innerHTML = `<span class="mark">learned-rope</span><nav aria-label="Bölümler">
    <a href="#bungee">Bungee atlayışı</a><a href="#compare" title="ip modelinin tek tek sınandığı sahneler ve lif seviyesi simülasyon">İp laboratuvarı</a></nav><span class="be"></span><span class="fps"></span>`;
  const [jump, lab] = Array.from(hud.querySelectorAll('a'));
  const menu = sceneMenu([...LABELS.filter((l) => l.key !== 'bungee'), FIBRE], (key) => { location.hash = key; });
  return {
    set(key) {
      const inLab = key !== 'bungee';
      jump.toggleAttribute('aria-current', !inLab); lab.toggleAttribute('aria-current', inLab);
      if (inLab) lab.href = `#${key}`;               // back to the test one was at
      menu.show(inLab);
      if (inLab) menu.pick(key);
      if (hashKey() !== key) history.replaceState(null, '', `#${key}`);
    },
  };
}
