// The bungee jump and the laboratory's scenes as the picker shows them: name, pictogram (44 x 32; class r: the rope), and what there is
// to see, in a sentence.
import type { Label } from './ui';

export type Scenario = 'hang' | 'span' | 'bar' | 'pole' | 'free' | 'compare' | 'drop' | 'classic' | 'cut' | 'tow' | 'wall' | 'bungee';

const box = (x: number, y: number, s: number) => `<rect class="f" x="${x - s / 2}" y="${y}" width="${s}" height="${s}" rx="1"/>`;

export const LABELS: (Label & { key: Scenario; title: string; lead: string })[] = [
  { key: 'bungee', name: 'Bungee', title: 'Bungee jump', lead: '50 metres down from the bridge. How many cords hold you, how few break? And what would a rope that hardly stretches do?',
    icon: '<path d="M2 6h28M4 6q12 -1 22 0M6 6v5M14 6v3M22 6v5M3 14q12 -9 24 0"/><path class="r" d="M30 6q5 6 3 14"/><circle class="f" cx="33" cy="29" r="2"/><path d="M33 26.500v-5M33 24l-4 3M33 24l4 3"/>' },
  { key: 'drop', name: 'Drop', title: 'Catch a falling weight', lead: 'The same weight falls on four ropes. A stretchy rope catches it softly, a stiff one breaks.',
    icon: `<path d="M8 3h28"/><path class="r" d="M22 3q-10 14 -5 14t5 -6"/>${box(22, 12, 9)}<path d="M15 25l7 5 7 -5M22 23v7"/>` },
  { key: 'wall', name: 'Break wall', title: 'One rope, 64 times', lead: 'The same rope and the same drop: some break, some hold. Can your computer keep up?',
    icon: '<path d="M2 4h40"/><path class="r" d="M6 4v15M14 4v15M22 4v6M22 15v4M30 4v15M38 4v5M38 14v5"/><path class="f" d="M3 19h6v6H3zM11 19h6v6h-6zM19 24h6v6h-6zM27 19h6v6h-6zM35 24h6v6h-6z"/>' },
  { key: 'tow', name: 'Tow', title: 'Towing with a slack rope', lead: 'The tug sets off and the slack rope snaps tight. Nylon flings the block, steel comes close to breaking.',
    icon: `<path d="M25 24v-11h9l6 5v6z"/><circle class="f" cx="29" cy="25" r="3"/><circle class="f" cx="37" cy="25" r="3"/><path class="r" d="M12 22q7 5 13 -1"/>${box(7, 18, 10)}<path d="M2 29h40"/>` },
  { key: 'compare', name: 'Four ropes', title: 'Four ropes side by side', lead: 'The same weight on four ropes. Raise it and watch them break one by one.',
    icon: `<path d="M3 4h38"/><path class="r" d="M8 4v12M17 4v14M26 4v10M35 4v18"/>${box(8, 16, 6)}${box(17, 18, 6)}${box(26, 14, 6)}${box(35, 22, 6)}` },
  { key: 'cut', name: 'Cut rope', title: 'Cut rope', lead: 'One intact, one cut in the middle. The weight rises by itself until both break.',
    icon: `<path d="M8 3h28"/><path class="r" d="M14 3v18M30 3v7M30 15v6"/><path d="M26 12.500h8" stroke-dasharray="2 2"/>${box(14, 21, 8)}${box(30, 21, 8)}` },
  { key: 'classic', name: 'Classic / learned', title: 'Classic and learned model', lead: 'The same rope with two models. Drop the weight again and again: the rope remembers.',
    icon: '<path d="M6 4v24h34"/><path class="r" d="M6 28q16 -2 28 -22"/><path d="M6 28L36 12" stroke-dasharray="3 3"/>' },
  { key: 'hang', name: 'Hanging weight', title: 'Hanging weight', lead: 'Take the rope with the mouse, pull it, throw it.',
    icon: `<path d="M12 3h20"/><path class="r" d="M22 3v16"/>${box(22, 19, 11)}` },
  { key: 'bar', name: 'Over a bar', title: 'Over a bar', lead: 'A sharply bent rope breaks earlier. Make the bar thinner and compare.',
    icon: `<path class="r" d="M5 14L18 7q8 -4 9 5v8"/><circle cx="21" cy="11.500" r="4"/>${box(27, 20, 10)}<path d="M5 10v20"/>` },
  { key: 'pole', name: 'Round a pole', title: 'Round a pole', lead: 'Take the free end and walk it round the pole. After two turns friction holds the load.',
    icon: '<path d="M18 2h8v28h-8z"/><path class="r" d="M3 26q12 0 15 -4l8 -3M18 17l8 -3M18 12l8 -3q8 -3 15 1"/>' },
  { key: 'span', name: 'Two posts', title: 'Between two posts', lead: 'A small weight in the middle, a large pull at the posts: the flatter the rope, the larger the force.',
    icon: `<path d="M5 6v24M39 6v24"/><path class="r" d="M5 7L22 15L39 7"/>${box(22, 15, 9)}` },
  { key: 'free', name: 'Free rope', title: 'Free rope on the floor', lead: 'Take it, lift it, throw it. Steel resists bending, nylon curls softly.',
    icon: '<path class="r" d="M4 21q6 -13 13 -4t13 1q6 -8 10 1"/><path d="M2 28h40"/>' },
];

/** The fibre-level reference simulation (its own viewer, tensile.ts): where the learned law comes from. */
export const FIBRE: Label & { title: string; lead: string } = { key: 'tensile', name: 'Fibre simulation', title: 'Inside the rope',
  lead: 'The same ropes, fibre by fibre, pulled apart. The model learned from simulations like this one.',
  icon: '<circle cx="22" cy="9" r="6.500"/><circle cx="15" cy="21" r="6.500"/><circle cx="29" cy="21" r="6.500"/><g class="f"><circle cx="22" cy="6.500" r="1.500"/><circle cx="19.500" cy="10.500" r="1.500"/><circle cx="24.500" cy="10.500" r="1.500"/><circle cx="15" cy="18.500" r="1.500"/><circle cx="12.500" cy="22.500" r="1.500"/><circle cx="17.500" cy="22.500" r="1.500"/><circle cx="29" cy="18.500" r="1.500"/><circle cx="26.500" cy="22.500" r="1.500"/><circle cx="31.500" cy="22.500" r="1.500"/></g>' };
