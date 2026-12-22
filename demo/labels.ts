// The bungee jump and the laboratory's scenes as the picker shows them: name, pictogram (44 x 32; class r: the rope), and what there is
// to see, in a sentence.
import type { Label } from './ui';

export type Scenario = 'hang' | 'span' | 'bar' | 'pole' | 'free' | 'compare' | 'drop' | 'classic' | 'cut' | 'tow' | 'bungee';

const box = (x: number, y: number, s: number) => `<rect class="f" x="${x - s / 2}" y="${y}" width="${s}" height="${s}" rx="1"/>`;

export const LABELS: (Label & { key: Scenario; title: string; lead: string })[] = [
  { key: 'bungee', name: 'Bungee', title: 'Bungee atlayışı', lead: 'Köprüden 50 metre. Kaç kordon seni tutar, kaçı kopar?',
    icon: '<path d="M2 6h28M4 6q12 -1 22 0M6 6v5M14 6v3M22 6v5M3 14q12 -9 24 0"/><path class="r" d="M30 6q5 6 3 14"/><circle class="f" cx="33" cy="29" r="2"/><path d="M33 26.500v-5M33 24l-4 3M33 24l4 3"/>' },
  { key: 'drop', name: 'Düşme', title: 'Düşen ağırlığı yakala', lead: 'Aynı ağırlık dört ipe birden düşer. Uzayan ip yumuşak yakalar, sert ip kopar.',
    icon: `<path d="M8 3h28"/><path class="r" d="M22 3q-10 14 -5 14t5 -6"/>${box(22, 12, 9)}<path d="M15 25l7 5 7 -5M22 23v7"/>` },
  { key: 'tow', name: 'Çekme', title: 'Gevşek iple çekme', lead: 'Araç kalkınca gevşek ip aniden gerilir. Naylon bloğu savurur, çelik kopma sınırına gelir.',
    icon: `<path d="M25 24v-11h9l6 5v6z"/><circle class="f" cx="29" cy="25" r="3"/><circle class="f" cx="37" cy="25" r="3"/><path class="r" d="M12 22q7 5 13 -1"/>${box(7, 18, 10)}<path d="M2 29h40"/>` },
  { key: 'compare', name: 'Dört ip', title: 'Dört ip yan yana', lead: 'Aynı ağırlık dört ipte. Ağırlığı artır, sırayla kopmalarını izle.',
    icon: `<path d="M3 4h38"/><path class="r" d="M8 4v12M17 4v14M26 4v10M35 4v18"/>${box(8, 16, 6)}${box(17, 18, 6)}${box(26, 14, 6)}${box(35, 22, 6)}` },
  { key: 'cut', name: 'Kesik ip', title: 'Kesik ip', lead: 'Biri sağlam, biri ortadan kesik. Ağırlık ikisi de kopana kadar kendiliğinden artar.',
    icon: `<path d="M8 3h28"/><path class="r" d="M14 3v18M30 3v7M30 15v6"/><path d="M26 12.500h8" stroke-dasharray="2 2"/>${box(14, 21, 8)}${box(30, 21, 8)}` },
  { key: 'classic', name: 'Klasik / öğrenilmiş', title: 'Klasik ve öğrenilmiş model', lead: 'Aynı ip iki modelle. Tekrar tekrar bırak: ip geçmişini hatırlar.',
    icon: '<path d="M6 4v24h34"/><path class="r" d="M6 28q16 -2 28 -22"/><path d="M6 28L36 12" stroke-dasharray="3 3"/>' },
  { key: 'hang', name: 'Asılı ağırlık', title: 'Asılı ağırlık', lead: 'İpi fareyle tut, çek, savur.',
    icon: `<path d="M12 3h20"/><path class="r" d="M22 3v16"/>${box(22, 19, 11)}` },
  { key: 'bar', name: 'Çubuk üstü', title: 'Çubuk üstünden', lead: 'Keskin bükülen ip daha erken kopar. Çubuğu incelt ve karşılaştır.',
    icon: `<path class="r" d="M5 14L18 7q8 -4 9 5v8"/><circle cx="21" cy="11.500" r="4"/>${box(27, 20, 10)}<path d="M5 10v20"/>` },
  { key: 'pole', name: 'Direğe dolama', title: 'Direğe dolama', lead: 'İpin ucunu tutup direğin etrafında dolaştır. İki turdan sonra sürtünme yükü tutar.',
    icon: '<path d="M18 2h8v28h-8z"/><path class="r" d="M3 26q12 0 15 -4l8 -3M18 17l8 -3M18 12l8 -3q8 -3 15 1"/>' },
  { key: 'span', name: 'İki direk', title: 'İki direk arası', lead: 'Ortadaki ağırlık küçük, direklerdeki çekme büyük: ip düzleştikçe kuvvet katlanır.',
    icon: `<path d="M5 6v24M39 6v24"/><path class="r" d="M5 7L22 15L39 7"/>${box(22, 15, 9)}` },
  { key: 'free', name: 'Serbest ip', title: 'Yerde serbest ip', lead: 'Tut, kaldır, savur. Çelik eğilmeye direnir, naylon yumuşak kıvrılır.',
    icon: '<path class="r" d="M4 21q6 -13 13 -4t13 1q6 -8 10 1"/><path d="M2 28h40"/>' },
];

/** The fibre-level reference simulation (its own viewer, tensile.ts): where the learned law comes from. */
export const FIBRE: Label = { key: 'tensile', name: 'Lif simülasyonu',
  icon: '<circle cx="22" cy="9" r="6.500"/><circle cx="15" cy="21" r="6.500"/><circle cx="29" cy="21" r="6.500"/><g class="f"><circle cx="22" cy="6.500" r="1.500"/><circle cx="19.500" cy="10.500" r="1.500"/><circle cx="24.500" cy="10.500" r="1.500"/><circle cx="15" cy="18.500" r="1.500"/><circle cx="12.500" cy="22.500" r="1.500"/><circle cx="17.500" cy="22.500" r="1.500"/><circle cx="29" cy="18.500" r="1.500"/><circle cx="26.500" cy="22.500" r="1.500"/><circle cx="31.500" cy="22.500" r="1.500"/></g>' };
