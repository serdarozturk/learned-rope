// Interactive rope preview: gravity, ground and bar contact, mouse drag / throw, hanging
// weights, weakest-link breaking. Classic physics with the calibrated rope-level laws
// (demo/rope/materials.ts), or the learned rope networks (demo/rope/learned.ts, on the GPU when
// it allows). The "compare" scene hangs the four learned ropes side by side under one weight.
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { Chain, G, weakest, weightSide } from './rope/chain';
import { CUTS, MATERIALS, RopeMaterial, bendEfficiency } from './rope/materials';
import { loadLearnedMaterials } from './rope/learned';
import { GpuChain, initGpu } from './rope/gpuChain';
import { RopeMesh, lookOf } from './rope/ropeMesh';
import { dropShape } from './rope/dropShape';
import { HITCH_Y, towShape } from './rope/towShape';
import { Closeup, Fray } from './closeup';
import { createBungee, type Bungee } from './bungee/scene';

const N = 81;            // nodes
const LENGTH = 2.0;      // m
const BEAM_Y = 3.2;   // high enough that a heavy block on a stretched nylon rope stays off the ground

type Scenario = 'hang' | 'span' | 'bar' | 'pole' | 'free' | 'compare' | 'drop' | 'classic' | 'cut' | 'tow' | 'bungee';
const SCENARIOS: [Scenario, string][] = [
  ['hang', 'Asılı ağırlık'],
  ['span', 'İki direk arası'],
  ['bar', 'Çubuk üstünden'],
  ['pole', 'Direğe dolama'],
  ['free', 'Serbest (yerde)'],
  ['compare', 'Dört ip yan yana'],
  ['drop', 'Düşme (dört ip)'],
  ['classic', 'Klasik / öğrenilmiş (düşme)'],
  ['cut', 'Kesik ip (yük artar)'],
  ['tow', 'Çekme (üç ip)'],
  ['bungee', 'Bungee atlayışı'],
];
// scenes with several ropes; scenes that drop a weight
const MULTI = (s: Scenario) => s === 'compare' || s === 'drop' || s === 'classic' || s === 'cut' || s === 'tow';
// the cut scene: an intact rope and the same rope cut in the middle, the weight rising until both
// break (to 1.3 x MBL in CUT_RAMP s: slow against the bounce of the weight, ~1 s)
const CUT_SEG = (N - 1) / 2;
const CUT_RAMP = 14;   // s
const DROPS = (s: Scenario) => s === 'drop' || s === 'classic';
// the classic / learned scene: the same rope with both models, side by side
const CLASSIC_DX = 0.9;
// drop scene: 1 m ropes, the weight held `fall` above the taut point for DROP_HOLD s, then let go
const DROP_LENGTH = 1.0;
const DROP_FALLS: [number, string][] = [[0.5, 'düşüş 0,5 m'], [0.25, 'düşüş 0,25 m'], [1.0, 'düşüş 1 m']];
const DROP_HOLD = 0.8;   // s
// The drop runs in slow motion: the catch lasts milliseconds, and at the preview's 1/60 s frame
// (24 substeps, 0.7 ms) the peak is off (CPU chain, 81 kg, 0.5 m on 1 m: polyester 6.3 kN
// against 8.6 converged, a steel rope 66 kN against ~30). A quarter of the frame per frame gives
// the converged peaks (tools/drop_scene.ts at 240 / 1200 Hz: nylon 5.88 / 5.86, polyester
// 8.58 / 8.58 kN) at the same cost per frame.
const DROP_SLOW = 4;
// the compare scene, left to right
const COMPARE: [string, string][] = [
  ['nylon_learned', 'naylon'], ['polyester_learned', 'polyester'], ['steel_learned', 'çelik'], ['shockcord_learned', 'kordon'],
];
// m between the ropes: the blocks keep out of each other, and the heaviest (2500 kg) is 0.68 m
// wide; closer, they grew into each other as the weight rose and were pushed apart in one step
// (a steel rope broke in 10 places at once)
const COMPARE_DX = 0.8;
// pole scene: a 3 m rope on the ground, tied to a stake; the hand carries its free end round the
// pole (or swings it), and the friction on the pole holds the stake
// side: T_hand / T_stake <= e^(mu phi) (capstan, a bollard). The hand moves on a level plane at
// POLE_HAND_Y.
const POLE: import('./rope/chain').Bar = { x: 0, y: 0, r: 0.05, z0: 0, z1: 1.2, mu: 0.25, vertical: true };
const POLE_LENGTH = 3.0;
const POLE_STAKE = [-1.0, 0.25];   // x, z
const POLE_HAND_Y = 0.5;
// tow scene: a vehicle pulls three steel blocks (sleds, ground friction 0.6) on 4 m ropes lying
// slack on the ground (TOW_SLACK more rope than the straight way); it waits TOW_HOLD s, speeds up
// at TOW_ACC to the picked speed, runs TOW_RUN m and stops. The hitch is the hand mechanism made
// rigid (a vehicle does not give). 60 Hz is enough here: tools/tow_scene.ts at 60 / 240 Hz gives
// peaks within 1-5 % (500 kg at 2 m/s: nylon 7.67 / 7.55, steel 28.7 / 27.4 kN).
const TOW_LENGTH = 4.0, TOW_SLACK = 0.5, TOW_HOLD = 1.0, TOW_ACC = 3, TOW_RUN = 7, TOW_X0 = -1.0;
const TOW_SPEEDS: [number, string][] = [[2, 'araç 2 m/s'], [1, 'araç 1 m/s'], [3, 'araç 3 m/s']];
// The shock cord is left out: it cannot drag a block heavier than ~240 kg (its MBL over the
// friction), and it would stretch past 140 %, the learned model's known gap (open item 1), where
// it held 0.1 kN at 150 % instead of breaking. Defaults: 306 kg at 2 m/s, where tools/tow_scene.ts
// gives nylon 4.9, polyester 6.8 and steel 23.1 kN (steel broke with 3 of 4 strength draws).
// the camera follows the middle between the vehicle and the blocks (TOW_MID0 at the start) and
// looks left of it, so the scene is clear of the panel on the left of the screen
const TOW_MID0 = TOW_X0 - TOW_LENGTH / 2, TOW_VIEW_X = TOW_MID0 - 1.3;
const TOW_ROPES = [['nylon_learned', 'naylon'], ['polyester_learned', 'polyester'], ['steel_learned', 'çelik']] as const;

// Slow motion round a break. The simulation itself runs in finer steps then (it is not a replay), so
// the ends' recoil, over in some 20 ms, is there to be seen. It starts when a rope comes near its
// local strength; a snatch passes that point within a few ms, so those scenes start earlier.
// (1 / speed; the drop scenes are 4 times slower already, and far finer steps than theirs at 24 would
// drown in the GPU's single precision)
const SLOW_NEAR = 8, SLOW_BREAK = 24, SLOW_FIRST = (s: Scenario) => (DROPS(s) ? 24 : 60);
const NEAR = (s: Scenario) => (DROPS(s) || s === 'tow' ? 0.55 : 0.965);
const NEAR_MAX = 4, BREAK_SHOW = 2.6;    // s on the screen

type AnyChain = Chain | GpuChain;
interface Rope {
  chain: AnyChain; mat: RopeMaterial; fray: Fray; mesh: RopeMesh; weight: THREE.Mesh; weightNode: number;
  visR: number; len: number; name: string;
  // drop scenes: start shape, peaks of the earlier drops, and the rebound of this one (lowest
  // point of the catch, then the highest point after it)
  start?: number[][]; peaks: number[]; yLow: number; yUp: number; low: boolean;
  // cut scene: the load (N) when the rope broke, and the expected break load of the cut
  breakN?: number; cutEff?: number;
  // tow scene: the lane (z), the block's start x and its fastest speed
  // (speed from the block's travel: the GPU chain reads back positions only)
  lane?: number; blockX0?: number; blockVmax?: number; bSample?: number[];
}

export async function startInteractive(renderer: THREE.WebGPURenderer, ui: HTMLElement) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x15171a);
  scene.fog = new THREE.Fog(0x15171a, 9, 22);
  const camera = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, 0.01, 100);
  camera.position.set(2.2, 2.0, 4.8);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 1.5, 0);
  controls.update();
  // lighting: a soft room environment (reflections on the steel), a sky / ground fill and one sun
  // with shadows on the floor
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = 0.35;
  scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x3a3226, 0.8));
  const sun = new THREE.DirectionalLight(0xfff3e2, 2.6);
  sun.position.set(2.5, 6, 3.5);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -3.5, right: 3.5, top: 4.5, bottom: -2.5, near: 1, far: 16 });
  sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.01;
  scene.add(sun);
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(40, 40),
    new THREE.MeshStandardMaterial({ color: 0x2a2c30, roughness: 0.92 }));
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  scene.add(floor);
  const grid = new THREE.GridHelper(8, 32, 0x4a5058, 0x34383e);
  grid.position.y = 0.0005;
  scene.add(grid);

  // props (shown per scenario)
  const metal = new THREE.MeshStandardMaterial({ color: 0x6a717b, metalness: 0.8, roughness: 0.4 });
  const wood = new THREE.MeshStandardMaterial({ color: 0x7a5c3a, roughness: 0.8 });
  const beam = new THREE.Mesh(new THREE.BoxGeometry(1, 0.08, 0.08), metal);
  beam.position.y = BEAM_Y + 0.04;
  const gallows = new THREE.Mesh(new THREE.BoxGeometry(0.08, BEAM_Y + 0.08, 0.08), metal);
  gallows.position.y = (BEAM_Y + 0.08) / 2;
  const postL = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, 1.6, 16), wood);
  const postR = postL.clone();
  postL.position.set(-0.9, 0.8, 0); postR.position.set(0.9, 0.8, 0);
  // bar scenario: rope tied to a post at ANCHOR, over the bar, weight on the other end; the
  // friction on the bar makes the two sides differ (capstan: T_high / T_low <= e^(mu theta)).
  // The anchor sits high so the hanging side is the longer one: with a ground anchor the
  // longer anchor side pulled the rope over the bar while the weight was still ramping in,
  // and the weight then fell back and was caught by the rope (a real, but unwanted, shock load
  // that snaps a steel rope: a stiff rope arresting a falling mass sees many times its weight).
  // bar diameters to pick: thin ones (a carabiner) are thinner than a segment; the chain wraps
  // those segments round the bar (Chain.wrapSide)
  const BAR_DIAMETERS: [number, string][] = [[0.06, 'çubuk 6 cm'], [0.02, 'çubuk 2 cm'], [0.01, 'karabina 1 cm']];
  const BAR = { x: 0, y: 2.4, r: 0.03, z0: -0.6, z1: 0.6, mu: 0.25 };
  const ANCHOR = [-0.8, 2.0];
  const BAR_LENGTH = 2.6;
  const bar = new THREE.Mesh(new THREE.CylinderGeometry(BAR.r, BAR.r, BAR.z1 - BAR.z0, 24), metal);
  bar.rotation.x = Math.PI / 2; bar.position.set(BAR.x, BAR.y, 0);
  const barLegs = [-0.6, 0.6].map((z) => {
    const m = new THREE.Mesh(new THREE.BoxGeometry(0.05, BAR.y, 0.05), metal);
    m.position.set(0, BAR.y / 2, z); return m;
  });
  const anchor = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, ANCHOR[1] + 0.1, 16), wood);
  anchor.position.set(ANCHOR[0], (ANCHOR[1] + 0.1) / 2, 0);
  const pole = new THREE.Mesh(new THREE.CylinderGeometry(POLE.r, POLE.r, POLE.z1, 32), wood);
  pole.position.set(POLE.x, POLE.z1 / 2, POLE.y);
  const stake = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.03, 0.3, 12), wood);
  stake.position.set(POLE_STAKE[0], 0.15, POLE_STAKE[1]);
  // tow scene: the vehicle, its rear (the hitches) at x = towX
  const towW = 3 * COMPARE_DX + 0.4;
  const truck = new THREE.Group();
  const paint = new THREE.MeshStandardMaterial({ color: 0x9a3a2a, metalness: 0.3, roughness: 0.55 });
  const body = new THREE.Mesh(new THREE.BoxGeometry(2.2, 0.9, towW), paint);
  body.position.set(1.15, 0.85, 0);
  const cab = new THREE.Mesh(new THREE.BoxGeometry(1.0, 0.7, towW * 0.9), paint);
  cab.position.set(1.7, 1.65, 0);
  const hitchBar = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.08, towW), metal);
  hitchBar.position.set(0.0, HITCH_Y, 0);
  truck.add(body, cab, hitchBar);
  for (const wx of [0.55, 1.9]) for (const s of [-1, 1]) {
    const wheel = new THREE.Mesh(new THREE.CylinderGeometry(0.4, 0.4, 0.25, 24), new THREE.MeshStandardMaterial({ color: 0x1b1c1e, roughness: 0.9 }));
    wheel.rotation.x = Math.PI / 2; wheel.position.set(wx, 0.4, s * (towW / 2 - 0.1));
    truck.add(wheel);
  }
  truck.traverse((o) => { o.castShadow = o.receiveShadow = true; });
  truck.visible = false;
  scene.add(truck);
  const props = [beam, gallows, postL, postR, bar, anchor, ...barLegs, pole, stake];
  for (const m of props) m.castShadow = m.receiveShadow = true;
  scene.add(...props);

  // ropes: a pool of smooth tubes and weight blocks (one in use, four in the compare scene)
  const weightMat = new THREE.MeshStandardMaterial({ color: 0x8a8f96, metalness: 0.85, roughness: 0.35 });
  const pool = COMPARE.map(() => {
    const mesh = new RopeMesh(N - 1);
    const weight = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), weightMat);
    weight.castShadow = weight.receiveShadow = true;
    mesh.mesh.visible = weight.visible = false;
    const fray = new Fray();
    scene.add(mesh.mesh, weight, fray.group);
    return { mesh, weight, fray };
  });
  const grabMark = new THREE.Mesh(new THREE.SphereGeometry(0.025, 16, 12),
    new THREE.MeshBasicMaterial({ color: 0xe0b060 }));
  grabMark.visible = false;
  scene.add(grabMark);

  ui.innerHTML = `
    <div class="row" id="ctl"><select id="mat"></select><select id="scn"></select><select id="barD"></select><select id="fall"></select><select id="cutSel"></select><select id="speed"></select><button id="reset">Sıfırla</button><button id="redrop" title="ağırlığı aynı yere kaldırıp yeniden bırak; ip yükleme geçmişini korur">Tekrar bırak</button></div>
    <div id="bungee" style="display:none"></div><div id="std">
    <div class="row"><label id="gpuRow" title="öğrenilmiş malzemeler ekran kartında"><input id="gpu" type="checkbox" checked> GPU</label>
      <label title="ipi gerilim / yerel dayanım oranına göre renklendir"><input id="heat" type="checkbox"> gerilim rengi</label>
      <label title="sağ üstte kopmaya en yakın nokta"><input id="close" type="checkbox" checked> yakın çekim</label>
      <label title="kopma yaklaşınca ve kopunca zaman yavaşlar, fizik adımı incelir"><input id="slowmo" type="checkbox" checked> kopmada ağır çekim</label></div>
    <div class="row"><span style="width:62px">Ağırlık</span>
      <input id="kg" type="range" min="0" max="100" value="30" style="flex:1"><span id="kgv" style="width:70px;text-align:right"></span></div>
    <div class="row" id="stats" style="display:block;line-height:1.5"></div>
    <div class="legend" id="legend" style="display:none"><span>gerilim / yerel dayanım:</span><span class="bar"></span><span>0 → 1</span></div>
    <div style="font-size:11px;color:#999;margin-top:6px">İpi fareyle tutup sürükle, bırakınca fırlar. El bir insan kadar güçlü: en çok 0,6 kN çeker, fazlasında ip elde kayar. Boş yerde sürüklemek kamerayı döndürür.
      Klasik fizik önizlemesi: malzeme eğrileri kalibre edilmiş ürünlerden. "Öğrenilmiş" seçenekleri
      lif simülasyonundan eğitilmiş halat ağlarını kullanır (bu zincirde uzama, yükleme geçmişi, kalıcı uzama ve eğilme sertliği).
      Çubuk üzerinde bükülen ip, lif simülasyonunun pim deneylerindeki kadar zayıflar.</div></div>`;
  const matSel = ui.querySelector<HTMLSelectElement>('#mat')!;
  const scnSel = ui.querySelector<HTMLSelectElement>('#scn')!;
  const kgIn = ui.querySelector<HTMLInputElement>('#kg')!;
  const kgv = ui.querySelector<HTMLSpanElement>('#kgv')!;
  const stats = ui.querySelector<HTMLDivElement>('#stats')!;
  const ALL = [...MATERIALS, ...(await loadLearnedMaterials())];
  // learned materials run on the GPU when it allows the chain kernel (else the CPU chain)
  const gpuCtx = await initGpu();
  const gpuIn = ui.querySelector<HTMLInputElement>('#gpu')!;
  if (!gpuCtx) ui.querySelector<HTMLElement>('#gpuRow')!.style.display = 'none';
  for (const m of ALL) matSel.add(new Option(m.label, m.key));
  for (const [k, l] of SCENARIOS) scnSel.add(new Option(l, k));
  const barSel = ui.querySelector<HTMLSelectElement>('#barD')!;
  for (const [d, l] of BAR_DIAMETERS) barSel.add(new Option(l, String(d)));
  const fallSel = ui.querySelector<HTMLSelectElement>('#fall')!;
  for (const [d, l] of DROP_FALLS) fallSel.add(new Option(l, String(d)));
  const redropBtn = ui.querySelector<HTMLButtonElement>('#redrop')!;
  const speedSel = ui.querySelector<HTMLSelectElement>('#speed')!;
  for (const [v, l] of TOW_SPEEDS) speedSel.add(new Option(l, String(v)));
  const cutSel = ui.querySelector<HTMLSelectElement>('#cutSel')!;
  // the cuts the fibre-level tests have for the picked rope
  function fillCuts() {
    const list = CUTS[matSel.value.replace(/_learned$/, '')] ?? [];
    const keep = cutSel.selectedIndex;
    cutSel.innerHTML = '';
    for (const [i, o] of list.entries()) cutSel.add(new Option(`kesik: ${o.label}`, String(i)));
    if (keep >= 0 && keep < list.length) cutSel.selectedIndex = keep;
  }
  // a mark on the cut
  const cutMark = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 12), new THREE.MeshStandardMaterial({ color: 0xff7a30, emissive: 0x662200 }));
  cutMark.visible = false;
  scene.add(cutMark);
  // the close-up and the slow motion (pick() below)
  const closeup = new Closeup();
  const closeIn = ui.querySelector<HTMLInputElement>('#close')!, slowIn = ui.querySelector<HTMLInputElement>('#slowmo')!;
  let near = 0, slowBy = 1;                         // s spent near a break; 1 / speed now
  let broke: Rope | null = null, brokeFor = 0;      // the rope that broke last, s on the screen since
  const known = new Set<Rope>();                    // broken ropes already shown
  let risk = 0, riskRope: Rope | null = null, riskSeg = 0;
  /** The point nearest to breaking over all ropes, and the speed the scene runs at. */
  function pick(dt: number) {
    risk = 0; riskRope = null;
    for (const r of ropes) {
      if (r.chain.brokeAt >= 0) { if (!known.has(r)) { known.add(r); broke = r; brokeFor = 0; } continue; }
      const [k, q] = weakest(r.chain);
      if (q > risk) { risk = q; riskRope = r; riskSeg = k; }
    }
    if (broke) { brokeFor += dt; if (brokeFor > BREAK_SHOW + 1.5 && riskRope && risk > 0.1) broke = null; }
    const at = NEAR(scenario);
    if (risk < 0.8 * at) near = 0; else if (risk > at && !broke) near += dt;
    const to = !slowIn.checked ? 1 : broke && brokeFor < BREAK_SHOW ? (brokeFor < 0.7 ? SLOW_FIRST(scenario) : SLOW_BREAK)
      : risk > at && near < NEAR_MAX ? (risk > 0.993 ? SLOW_FIRST(scenario) : SLOW_NEAR) : 1;
    // down at once, back up over half a second
    slowBy = to >= slowBy ? to : Math.max(to, slowBy * Math.exp(-dt / 0.2));
  }
  function drawCloseup(dt: number) {
    const r = broke ?? riskRope;
    closeup.show(closeIn.checked && !!r && (!!broke || risk > (closeup.on ? 0.08 : 0.12)));
    if (!closeup.on || !r) return;
    const k = broke ? r.chain.brokeAt : riskSeg, i = ropes.indexOf(r);
    const total = slowBy * (DROPS(scenario) ? DROP_SLOW : 1);
    closeup.aim(`${i}:${broke ? 'b' : ''}${known.size}`, r.chain, k, r.visR, camera.position, risk, !!broke, r.name, total, dt);
    const mark = cutMark.visible;
    cutMark.visible = false;
    closeup.render(renderer, scene);
    cutMark.visible = mark;
  }
  const heatIn = ui.querySelector<HTMLInputElement>('#heat')!;
  const legend = ui.querySelector<HTMLDivElement>('#legend')!;
  heatIn.onchange = () => {
    for (const p of pool) p.mesh.setHeat(heatIn.checked);
    legend.style.display = heatIn.checked ? '' : 'none';
  };

  // weight slider: quadratic 0 .. 2500 kg
  const sliderKg = () => Math.round(2500 * (Number(kgIn.value) / 100) ** 2);
  let ropes: Rope[] = [], scenario: Scenario = 'hang', heldRope: Rope | null = null;
  let kgNow = 0, seed = 1, lastScenario: Scenario = 'hang';
  let dropIn = -1;   // s until the drop scene lets its weights go (< 0: not waiting)
  let towX = TOW_X0, towV = 0, towIn = -1;   // tow scene: vehicle position, speed, s until it starts

  function makeRope(mat: RopeMaterial, pts: number[][], slot: number, name: string, len: number, weightNode: number,
    setup: (c: Chain) => void): Rope {
    const cpu = new Chain(mat, pts, seed++);
    setup(cpu);
    const chain = gpuCtx && gpuIn.checked && mat.branch ? new GpuChain(gpuCtx, cpu) : cpu;
    const { mesh, weight, fray } = pool[slot];
    const visR = Math.max(mat.diameter, 0.006);   // drawn at 2x the real radius so thin ropes stay visible
    mesh.setLook(lookOf(mat.key), visR / (mat.diameter / 2));
    mesh.mesh.visible = true;
    fray.setLook(lookOf(mat.key));
    return { chain, mat, fray, mesh, weight, weightNode, visR, len, name, peaks: [], yLow: Infinity, yUp: -Infinity, low: false };
  }

  // a drop rope: hanging in the slack start shape at x0, the weight held until dropIn runs out
  function makeDropRope(mat: RopeMaterial, x0: number, slot: number, name: string) {
    const start = dropShape(x0, BEAM_Y, DROP_LENGTH, Number(fallSel.value), N);
    const r = makeRope(mat, start, slot, name, DROP_LENGTH, N - 1, (c) => {
      c.pin(0); c.pin(N - 1); c.hang(N - 1, kgNow);
    });
    r.start = start;
    return r;
  }

  // lift the weights back to the start and drop them again; the ropes keep their history
  function redrop() {
    if (!DROPS(scenario) || dropIn >= 0) return;
    for (const r of ropes) {
      if (r.chain.brokeAt >= 0 || !r.start) continue;
      r.peaks.push(r.chain.peak);
      r.chain.place(r.start);
      r.chain.pin(r.weightNode);
      r.yLow = Infinity; r.yUp = -Infinity; r.low = false;
    }
    dropIn = DROP_HOLD;
  }

  // The bungee jump has a world of its own (demo/bungee/): its scene, camera, panel and clock. It is
  // loaded when it is first picked, and this file's scene rests while it runs.
  let bungee: Bungee | null = null, bungeeLoading = false;
  const bungeeUi = ui.querySelector<HTMLDivElement>('#bungee')!, stdUi = ui.querySelector<HTMLDivElement>('#std')!;
  function showBungee(on: boolean) {
    bungeeUi.style.display = on ? '' : 'none';
    stdUi.style.display = on ? 'none' : '';
    for (const id of ['mat', 'barD', 'fall', 'cutSel', 'speed', 'redrop', 'reset']) ui.querySelector<HTMLElement>(`#${id}`)!.style.display = on ? 'none' : '';
    controls.enabled = !on;
    if (!on) { bungee?.leave(); return; }
    if (bungee) { bungee.enter(); return; }
    if (bungeeLoading) return;
    bungeeLoading = true;
    bungeeUi.textContent = 'Vadi yükleniyor…';
    createBungee(renderer, bungeeUi, ALL.find((m) => m.key === 'shockcord_learned')!).then((b) => {
      bungee = b;
      if (scenario === 'bungee') b.enter();
    }).catch((e) => { bungeeLoading = false; bungeeUi.textContent = `Bungee sahnesi yüklenemedi: ${e}`; });
  }

  function build() {
    for (const r of ropes) if (r.chain instanceof GpuChain) r.chain.destroy();
    for (const p of pool) { p.mesh.mesh.visible = false; p.weight.visible = false; p.fray.group.visible = false; }
    closeup.show(false); near = 0; slowBy = 1; broke = null; brokeFor = 0; known.clear();
    scenario = scnSel.value as Scenario;
    showBungee(scenario === 'bungee');
    if (scenario === 'bungee') { ropes = []; heldRope = null; grabMark.visible = false; return; }
    if (DROPS(scenario) && !DROPS(lastScenario)) kgIn.value = '18';   // 81 kg, a person
    if (scenario === 'tow' && lastScenario !== 'tow') kgIn.value = '35';   // 306 kg
    matSel.style.display = MULTI(scenario) && scenario !== 'classic' && scenario !== 'cut' ? 'none' : '';
    BAR.r = Number(barSel.value) / 2;
    bar.scale.set(BAR.r / 0.03, 1, BAR.r / 0.03);
    barSel.style.display = scenario === 'bar' ? '' : 'none';
    fallSel.style.display = redropBtn.style.display = DROPS(scenario) ? '' : 'none';
    fillCuts();
    cutSel.style.display = scenario === 'cut' && cutSel.options.length ? '' : 'none';
    kgNow = 0;
    dropIn = -1;

    if (scenario === 'compare') {
      ropes = COMPARE.map(([key, name], j) => {
        const mat = ALL.find((m) => m.key === key)!;
        const x0 = (j - (COMPARE.length - 1) / 2) * COMPARE_DX;
        const pts = Array.from({ length: N }, (_, i) => [x0, BEAM_Y - i * LENGTH / (N - 1), 0]);
        return makeRope(mat, pts, j, name, LENGTH, N - 1, (c) => c.pin(0));
      });
    } else if (scenario === 'drop') {
      // the weights hang on the ropes at once (held), and are let go after DROP_HOLD
      kgNow = sliderKg();
      ropes = COMPARE.map(([key, name], j) => {
        const mat = ALL.find((m) => m.key === key)!;
        return makeDropRope(mat, (j - (COMPARE.length - 1) / 2) * COMPARE_DX, j, name);
      });
      dropIn = DROP_HOLD;
    } else if (scenario === 'cut') {
      // the picked rope twice, the right one cut in the middle; the weight rises from zero
      const mat = ALL.find((m) => m.key === matSel.value)!;
      const cut = CUTS[mat.key.replace(/_learned$/, '')]?.[Number(cutSel.value)];
      ropes = ['sağlam', 'kesik'].map((name, j) => {
        const x0 = (j - 0.5) * CLASSIC_DX;
        const pts = Array.from({ length: N }, (_, i) => [x0, BEAM_Y - i * LENGTH / (N - 1), 0]);
        const r = makeRope(mat, pts, j, name, LENGTH, N - 1, (c) => c.pin(0));
        if (j === 1 && cut && mat.cutEff) r.cutEff = r.chain.cutSegment(CUT_SEG, cut.c);
        return r;
      });
    } else if (scenario === 'tow') {
      // three learned ropes in lanes, each from the vehicle's hitch to its own block
      kgNow = sliderKg();
      towX = TOW_X0; towV = 0; towIn = TOW_HOLD;
      ropes = TOW_ROPES.map(([key, name], j) => {
        const mat = ALL.find((m) => m.key === key)!;
        const lane = (j - (TOW_ROPES.length - 1) / 2) * COMPARE_DX;
        const pts = towShape(TOW_X0, TOW_LENGTH, TOW_SLACK, kgNow, mat.diameter / 2, N, lane);
        const r = makeRope(mat, pts, j, name, TOW_LENGTH, N - 1, (c) => {
          c.hang(N - 1, kgNow);
          // the hitch: the hand mechanism made rigid (read by the GPU chain when it is built)
          c.handStiffness = 1e8; c.handMaxForce = 1e9;
        });
        r.chain.grab(0);
        r.chain.heldTarget = [TOW_X0, HITCH_Y, lane];
        r.lane = lane; r.blockX0 = pts[N - 1][0]; r.blockVmax = 0;
        return r;
      });
    } else if (scenario === 'classic') {
      // the picked rope with the classic law (left) and the learned one (right)
      kgNow = sliderKg();
      const base = matSel.value.replace(/_learned$/, '');
      ropes = [[base, 'klasik'], [`${base}_learned`, 'öğrenilmiş']].map(([key, name], j) =>
        makeDropRope(ALL.find((m) => m.key === key)!, (j - 0.5) * CLASSIC_DX, j, name));
      dropIn = DROP_HOLD;
    } else {
      const mat = ALL.find((m) => m.key === matSel.value)!;
      const len = scenario === 'bar' ? BAR_LENGTH : scenario === 'pole' ? POLE_LENGTH : LENGTH;
      const dl = len / (N - 1), rr = mat.diameter / 2;
      const overBar = polyline([[ANCHOR[0] + 0.045, ANCHOR[1]], [BAR.x - 0.01, BAR.y + BAR.r + rr],
        [BAR.x + 0.02, BAR.y + BAR.r + rr], [BAR.x + BAR.r + rr + 0.003, BAR.y], [BAR.x + BAR.r + rr + 0.003, -10]]);
      const pts: number[][] = [];
      for (let i = 0; i < N; i++) {
        const t = i * dl;
        if (scenario === 'bar') pts.push(overBar(t));
        else if (scenario === 'pole') pts.push([POLE_STAKE[0] + t, rr + 0.002, POLE_STAKE[1]]);   // on the ground, past the pole
        else if (scenario === 'hang') pts.push([0, BEAM_Y - t, 0]);
        else if (scenario === 'span') {
          // start already sagged (a V with the rope's own length), not straight: a straight start
          // drops the rope ~0.4 m and the catch is an artificial shock load
          const u = i / (N - 1), half = LENGTH / 2;
          const sag = Math.sqrt(Math.max(half * half - 0.81, 0));
          pts.push([-0.9 + 1.8 * u, 1.6 - sag * (1 - Math.abs(2 * u - 1)), 0]);
        }
        else pts.push([-LENGTH / 2 + t, mat.diameter / 2 + 0.002, 0]);
      }
      // the pole scene has no weight: a held block with the rope hanging under it pushed the
      // rope next to its knot round its edges, and a steel rope swung by its weighted end broke
      // there at 400 kN (notes: weights as boxes)
      const weightNode = scenario === 'span' ? (N - 1) / 2 : scenario === 'free' || scenario === 'pole' ? -1 : N - 1;
      ropes = [makeRope(mat, pts, 0, mat.label, len, weightNode, (c) => {
        if (scenario === 'hang') c.pin(0);
        if (scenario === 'span') { c.pin(0); c.pin(N - 1); }
        if (scenario === 'bar') { c.addBar(BAR); c.pin(0); }
        if (scenario === 'pole') { c.addBar(POLE); c.pin(0); }
      })];
    }

    // camera: framed for the scene when the scene changes (a reset keeps the user's view)
    const view = (s: Scenario) => (s === 'tow' ? 3 : s === 'pole' ? 2 : MULTI(s) ? 1 : 0);
    if (scenario !== lastScenario && view(scenario) !== view(lastScenario)) {
      const [p, t] = [[[2.2, 2.0, 4.8], [0, 1.5, 0]], [[1.4, 2.3, 6.4], [0, 1.8, 0]], [[1.1, 1.5, 2.0], [-0.25, 0.2, 0]],
        [[-5.5, 4.0, 8.0], [TOW_VIEW_X, 0.3, 0]]][view(scenario)];
      camera.position.set(p[0], p[1], p[2]);
      controls.target.set(t[0], t[1], t[2]);
      controls.update();
    }
    lastScenario = scenario;

    const onBeam = scenario === 'hang' || (MULTI(scenario) && scenario !== 'tow');
    truck.visible = scenario === 'tow';
    truck.position.x = towX;
    // the tow scene moves the camera and the sun along with it; back to the start
    sun.position.set(2.5, 6, 3.5); sun.target.position.set(0, 0, 0); sun.target.updateMatrixWorld();
    if (scenario === 'tow') { camera.position.x += TOW_VIEW_X - controls.target.x; controls.target.x = TOW_VIEW_X; }
    speedSel.style.display = scenario === 'tow' ? '' : 'none';
    beam.visible = gallows.visible = onBeam;
    const beamW = scenario === 'classic' || scenario === 'cut' ? 2 * CLASSIC_DX + 0.3 : MULTI(scenario) ? COMPARE.length * COMPARE_DX + 0.3 : 1.2;
    beam.scale.x = beamW;
    gallows.position.x = -beamW / 2;
    postL.visible = postR.visible = scenario === 'span';
    bar.visible = anchor.visible = scenario === 'bar';
    barLegs.forEach((m) => (m.visible = scenario === 'bar'));
    pole.visible = stake.visible = scenario === 'pole';
    kgIn.disabled = ropes[0].weightNode < 0 || scenario === 'cut';   // the cut scene raises it itself
  }

  // point at arclength t along a polyline (2D, z = 0)
  function polyline(P: number[][]) {
    return (t: number) => {
      for (let j = 0; j + 1 < P.length; j++) {
        const L = Math.hypot(P[j + 1][0] - P[j][0], P[j + 1][1] - P[j][1]);
        if (t <= L || j + 2 === P.length) {
          const u = t / L;
          return [P[j][0] + (P[j + 1][0] - P[j][0]) * u, P[j][1] + (P[j + 1][1] - P[j][1]) * u, 0];
        }
        t -= L;
      }
      return [0, 0, 0];
    };
  }

  matSel.onchange = scnSel.onchange = gpuIn.onchange = barSel.onchange = fallSel.onchange = cutSel.onchange = speedSel.onchange = () => build();
  // the drop and tow scenes start again with the new weight
  kgIn.onchange = () => { if (DROPS(scenario) || scenario === 'tow') build(); };
  ui.querySelector<HTMLButtonElement>('#reset')!.onclick = () => build();
  redropBtn.onclick = () => redrop();
  matSel.value = 'nylon';
  build();

  // --- mouse: grab the nearest node of any rope within 24 px, drag it on a camera-facing plane
  const ndc = new THREE.Vector2(), ray = new THREE.Raycaster(), plane = new THREE.Plane(), hit = new THREE.Vector3();
  const el = renderer.domElement;
  const toNdc = (e: PointerEvent) => ndc.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
  el.addEventListener('pointerdown', (e) => {
    if (scenario === 'tow' || scenario === 'bungee') return;   // the vehicle holds the ropes; no hand
    toNdc(e);
    let best = -1, bestD = 24, bestRope: Rope | null = null;
    const v = new THREE.Vector3();
    for (const r of ropes) {
      const c = r.chain;
      for (let i = 0; i < c.n; i++) {
        v.set(c.x[3 * i], c.x[3 * i + 1], c.x[3 * i + 2]).project(camera);
        const d = Math.hypot((v.x - ndc.x) * innerWidth / 2, (v.y - ndc.y) * innerHeight / 2);
        if (d < bestD && !c.pinned[i]) { bestD = d; best = i; bestRope = r; }
      }
    }
    if (!bestRope) return;
    const chain = bestRope.chain;
    heldRope = bestRope;
    controls.enabled = false;
    chain.grab(best);
    mouseTarget = [...chain.heldTarget];
    const p = new THREE.Vector3(chain.x[3 * best], chain.x[3 * best + 1], chain.x[3 * best + 2]);
    // the pole scene: the hand carries the rope round the pole on a level plane at POLE_HAND_Y
    if (scenario === 'pole') plane.setFromNormalAndCoplanarPoint(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, POLE_HAND_Y, 0));
    else plane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(new THREE.Vector3()).negate(), p);
    // keep the offset between the pointer and the node (up to 24 px, ~10 cm): the hand must not
    // jump to the pointer when it takes hold
    ray.setFromCamera(ndc, camera);
    grabOffset = ray.ray.intersectPlane(plane, hit) ? [hit.x - p.x, hit.y - p.y, hit.z - p.z] : [0, 0, 0];
    if (scenario === 'pole') grabOffset[1] = 0;   // the hand lifts the rope to the plane
    el.setPointerCapture(e.pointerId);
  }, { capture: true });
  el.addEventListener('pointermove', (e) => {
    if (!heldRope || heldRope.chain.held < 0) return;
    toNdc(e);
    ray.setFromCamera(ndc, camera);
    if (ray.ray.intersectPlane(plane, hit)) {
      mouseTarget = [hit.x - grabOffset[0], Math.max(hit.y - grabOffset[1], heldRope.chain.radius), hit.z - grabOffset[2]];
    }
  });
  const up = () => {
    if (heldRope && heldRope.chain.held >= 0) { heldRope.chain.release(); controls.enabled = true; }
    heldRope = null;
  };
  el.addEventListener('pointerup', up);
  el.addEventListener('pointercancel', up);

  // The held point follows the mouse at most at HAND_SPEED: a pointer that jumps half a metre in
  // one frame is a 30 m/s hand, and the rope (with a weight on it) took it as a shock load and broke
  const HAND_SPEED = 8;   // m/s
  let mouseTarget = [0, 0, 0], grabOffset = [0, 0, 0];
  function moveHand(h: number) {
    const chain = heldRope?.chain;
    if (!chain || chain.held < 0) return;
    const t = chain.heldTarget, d = [0, 1, 2].map((i) => mouseTarget[i] - t[i]);
    const len = Math.hypot(d[0], d[1], d[2]), f = Math.min(1, HAND_SPEED * h / (len || 1));
    chain.heldTarget = [t[0] + d[0] * f, t[1] + d[1] * f, t[2] + d[2] * f];
  }

  // ?debug: a handle for scripted checks of a scene (the hand driven from the console)
  if (new URLSearchParams(location.search).has('debug')) {
    (window as unknown as { __rope: unknown }).__rope = {
      ropes: () => ropes,
      grab(i: number, r = 0) { heldRope = ropes[r]; heldRope.chain.grab(i); mouseTarget = [...heldRope.chain.heldTarget]; },
      target(t: number[]) { mouseTarget = t; },
      release: () => up(),
      // a callback each simulated frame, with the simulated time: a script that drives the hand in
      // real time drifts when the page's frames are throttled (a hidden tab)
      onStep(f: ((t: number) => void) | null) { stepHook = f; },
      get time() { return simT; },
      get slow() { return slowBy; },
      closeup,
    };
  }

  // tow scene: the vehicle waits, speeds up to the picked speed, runs TOW_RUN m and brakes; each
  // rope's hitch follows it (the rigid hand, interpolated over the substeps by the chain)
  function driveVehicle(h: number) {
    if (towIn >= 0) { towIn -= h; return; }
    const V = Number(speedSel.value), stop = TOW_X0 + TOW_RUN;
    const brake = Math.sqrt(Math.max(0, 2 * TOW_ACC * (stop - towX)));
    towV = Math.max(0, Math.min(V, towV + TOW_ACC * h, brake));
    towX = Math.min(stop, towX + towV * h);
    for (const r of ropes) if (r.chain.held >= 0) r.chain.heldTarget = [towX, HITCH_Y, r.lane ?? 0];
  }

  let acc = 0, simT = 0, frameSim = 0;   // frameSim: simulated time of this frame
  let stepHook: ((t: number) => void) | null = null;

  function draw() {
    for (const r of ropes) {
      const { chain } = r;
      // heat colour of a segment: tension over its local strength, blue (0) to red (1)
      r.mesh.update(chain.x, chain.L0, chain.broken, r.visR, (k, out) => {
        const q = Math.min(chain.tension[k] / (chain.strength[k] * chain.bendFactor[k]), 1);
        out.setHSL((223 - 223 * q) / 360, 0.85, 0.35 + 0.25 * q);
      });
      r.fray.update(chain.x, chain.brokeAt, chain.n, r.visR, frameSim, chain.broken);
      r.weight.visible = r.weightNode >= 0 && kgNow > 0.05;
      if (r.weight.visible) {
        const s = weightSide(kgNow), x = chain.x, i = r.weightNode;
        r.weight.scale.set(s, s, s);
        r.weight.position.set(x[3 * i], x[3 * i + 1] - chain.boxDrop(i), x[3 * i + 2]);   // hangs under the knot
      }
    }
    // the cut: a mark round the cut segment while it holds
    const cr = scenario === 'cut' ? ropes.find((r) => r.chain.cutAt >= 0) : undefined;
    cutMark.visible = !!cr && !cr.chain.broken[cr.chain.cutAt];
    if (cr && cutMark.visible) {
      const k = cr.chain.cutAt, x = cr.chain.x;
      cutMark.position.set((x[3 * k] + x[3 * k + 3]) / 2, (x[3 * k + 1] + x[3 * k + 4]) / 2, (x[3 * k + 2] + x[3 * k + 5]) / 2);
      cutMark.scale.setScalar(cr.visR * 1.8);
    }
    const h = heldRope?.chain;
    grabMark.visible = !!h && h.held >= 0;
    if (h && grabMark.visible) grabMark.position.set(h.x[3 * h.held], h.x[3 * h.held + 1], h.x[3 * h.held + 2]);
  }

  const kN = (v: number) => (v / 1e3).toFixed(v < 1e3 ? 3 : 2);
  const maxTension = (c: AnyChain) => {
    let T = 0, k0 = 0;
    for (let k = 0; k < c.n - 1; k++) if (c.tension[k] > T) { T = c.tension[k]; k0 = k; }
    return [T, k0];
  };

  const num = (v: number, d = 1) => v.toFixed(d).replace('.', ',');

  // classic / learned: this drop and the earlier ones, the rebound, the state of each rope
  function classicStats() {
    const weightN = kgNow * G, base = ropes[0].mat;
    const nDrop = ropes[1].peaks.length + 1;
    let html = `<b>${base.label}</b> · ${kgNow.toFixed(0)} kg, ${num(Number(fallSel.value), 2)} m serbest düşüş, ` +
      `${DROP_LENGTH.toFixed(0)} m ip · <b>${nDrop}. düşme</b>` +
      (dropIn >= 0 ? ` · <b>${num(dropIn)} s</b> sonra bırakılıyor` : '') + ` · ağır çekim ×${DROP_SLOW}`;
    html += '<table style="width:100%;border-collapse:collapse;margin-top:4px"><tr style="color:#aaa"><td></td><td>MBL</td>' +
      '<td>tepe</td><td>önceki düşmeler</td><td>geri sıçrama</td><td>durum</td></tr>';
    for (const r of ropes) {
      const c = r.chain, broke = c.brokeAt >= 0;
      const reb = Number.isFinite(r.yUp) ? `${((r.yUp - r.yLow) * 100).toFixed(0)} cm` : '';
      const grounded = c.x[3 * r.weightNode + 1] <= c.nodeR[r.weightNode] + 1e-3;
      const state = broke ? '<span style="color:#f77"><b>KOPTU</b></span>' : grounded ? '<i>yerde</i>' : dropIn >= 0 ? '' : 'tuttu';
      html += `<tr><td><b>${r.name}</b></td><td>${kN(r.mat.mbl)}</td>` +
        `<td><b>${kN(c.peak)}</b> <span style="color:#999">(${num(c.peak / weightN)}×)</span></td>` +
        `<td>${r.peaks.map((p) => num(p / 1e3, 2)).join(' → ') || '–'}</td><td>${reb}</td><td>${state}</td></tr>`;
    }
    const key = base.key;
    html += '</table><span style="color:#999">kN · ×: ağırlığın katı · Solda klasik model: aynı ürüne ayarlı, elle yazılmış bir ' +
      'kuvvet eğrisi; kalıcı uzama tepe uzamanın sabit bir oranı, eğilme sertliği ve hız etkisi yok. Sağda öğrenilmiş model: ' +
      'lif simülasyonundan eğitilmiş; yükleme geçmişi, kalıcı uzama, yeniden yüklemede sertleşme, hız etkisi ve eğilme ' +
      'sertliği ondan geliyor. İlk düşmede tepeler yakın, çünkü ikisi de aynı ürüne ayarlı. Farkı görmek için ' +
      '<b>Tekrar bırak</b>: ağırlık aynı yere kalkar, ip geçmişini korur.' +
      (key === 'steel' ? ' Bırakmadan önce kamerayı yana çevirip halkaya bak: klasik çelik zincir gibi dar bir halka olarak sarkar, ' +
        'öğrenilmiş çeliğin eğilme sertliği halkayı 25–35 cm açar.' : '') +
      (key === 'shockcord' ? ' Kordonda klasik eğri %150 uzamanın üstünde elle eklenmiş bir kılıf kilitlenmesi içeriyor; öğrenilmiş ' +
        'modelde %140 üstü bilinen bir boşluk, bu yüzden ağırlık yere kadar iniyor.' : '') + '</span>';
    return html;
  }

  // cut scene: the load on each rope and where it broke, against the expected break loads
  function cutStats() {
    const mat = ropes[0].mat, base = mat.key.replace(/_learned$/, '');
    const cut = CUTS[base]?.[Number(cutSel.value)];
    if (!cut || !mat.cutEff) {
      return `<b>${mat.label}</b> · bu ip için lif simülasyonunda kesik deneyi yok (kordonun kesik durumları üretilmedi); iki ip de sağlam.`;
    }
    const W = kgNow * G;
    let html = `<b>${mat.label}</b> · sağdaki ip ortadan kesik: <b>${cut.label}</b> (yükün %${(100 * cut.c).toFixed(0)}'ini taşıyan lifler) · ` +
      `ağırlık <b>${kgNow.toFixed(0)} kg</b> (${kN(W)} kN), kendiliğinden artıyor`;
    html += '<table style="width:100%;border-collapse:collapse;margin-top:4px"><tr style="color:#aaa"><td></td><td>beklenen kopma</td>' +
      '<td>koptu</td><td>nerede</td></tr>';
    for (const r of ropes) {
      const c = r.chain, e = r.cutEff ?? 1;
      const where = c.brokeAt < 0 ? '' : c.brokeAt === c.cutAt ? '<b>kesikten</b>' : `segment ${c.brokeAt}`;
      html += `<tr><td><b>${r.name}</b></td><td>${kN(e * mat.mbl)}` + (r.cutEff ? ` <span style="color:#999">(×${e.toFixed(2)})</span>` : '') +
        `</td><td>${r.breakN ? `<span style="color:#f77"><b>${kN(r.breakN)}</b></span>` : ''}</td><td>${where}</td></tr>`;
    }
    html += `</table><span style="color:#999">kN · Beklenen kopma: sağlam ip için kopma yükü (MBL), kesik ip için MBL × kesik ` +
      `bölümün dayanım oranı (kaynak: ${mat.cutLabel}). Lif simülasyonunun kesik deneyinde bu oran <b>${cut.ref.toFixed(2)}</b>. ` +
      'Gerçek kopma, segmentlerin rastgele dayanımı yüzünden beklenenden birkaç yüzde sapar; sağlam ip en zayıf yerinden kopar.' +
      (mat.branch ? '' : ' Klasik model kesiği basit kuralla hesaplar: kalan lifler yükü aynı dayanımla taşır (malzemeyi "öğrenilmiş" seçip karşılaştır).') +
      ' Kesik bölümün esnekliği değişmiyor, yalnızca dayanımı.</span>';
    return html;
  }

  // tow scene: the snatch on each rope and how far its block came
  function towStats() {
    const V = Number(speedSel.value), drag = 0.6 * kgNow * G;
    let html = `Araç ${num(V)} m/s'ye çıkıp ${TOW_RUN} m gidiyor · her ipin ucunda <b>${kgNow.toFixed(0)} kg</b> blok ` +
      `(yerde sürtünme 0,6: sürüklemek için ${kN(drag)} kN) · ${TOW_LENGTH.toFixed(0)} m ip, ${num(TOW_SLACK)} m gevşek` +
      (towIn >= 0 ? ` · <b>${num(towIn)} s</b> sonra kalkıyor` : ` · araç ${num(towV)} m/s`) + ' · önden arkaya';
    html += '<table style="width:100%;border-collapse:collapse;margin-top:4px"><tr style="color:#aaa"><td></td><td>MBL</td>' +
      '<td>şimdi</td><td>tepe</td><td>blok</td><td>durum</td></tr>';
    for (const r of ropes) {
      const c = r.chain, broke = c.brokeAt >= 0, i = r.weightNode;
      const moved = c.x[3 * i] - (r.blockX0 ?? 0);
      const state = broke ? '<span style="color:#f77"><b>KOPTU</b></span>'
        : moved < 0.05 && towIn < 0 && towX > TOW_X0 + TOW_LENGTH ? '<i>blok kımıldamadı</i>' : '';
      html += `<tr><td><b>${r.name}</b></td><td>${kN(r.mat.mbl)}</td><td>${broke ? '' : kN(c.tension[0])}</td>` +
        `<td><b>${kN(c.peak)}</b> <span style="color:#999">(%${(100 * c.peak / r.mat.mbl).toFixed(0)})</span></td>` +
        `<td>${num(moved, 2)} m, en çok ${num(r.blockVmax ?? 0)} m/s</td><td>${state}</td></tr>`;
    }
    html += '</table><span style="color:#999">kN · Gevşek ip aniden gerilince blok bir anda araç hızına çekilir. Uzayan ip bu ' +
      'işi uzun yolda, düşük kuvvetle yapar ve fazla enerjiyi geri verip bloğu öne fırlatır (kinetik çekme halatları bu yüzden ' +
      'naylondur); sert çelikte tepe kuvvet çok yüksek. Kordon bu sahnede yok: bu blokları sürükleyemez ve %140 uzamanın ' +
      'üstünde modelin bilinen boşluğuna girer.</span>';
    return html;
  }

  function compareStats() {
    if (scenario === 'classic') return classicStats();
    if (scenario === 'cut') return cutStats();
    if (scenario === 'tow') return towStats();
    const weightN = kgNow * G;
    const drop = scenario === 'drop';
    let html = drop
      ? `${kgNow.toFixed(0)} kg (${kN(weightN)} kN), ${fallSel.value.replace('.', ',')} m serbest düşüş, ${DROP_LENGTH.toFixed(0)} m ip ` +
        `(düşme faktörü ${(Number(fallSel.value) / DROP_LENGTH).toFixed(2).replace('.', ',')})` +
        (dropIn >= 0 ? ` · <b>${dropIn.toFixed(1).replace('.', ',')} s</b> sonra bırakılıyor` : '') +
        ` · <b>ağır çekim ×${DROP_SLOW}</b> · soldan sağa`
      : `Aynı ağırlık dört ipte: ${kgNow.toFixed(0)} kg (${kN(weightN)} kN) · soldan sağa`;
    html += `<table style="width:100%;border-collapse:collapse;margin-top:4px"><tr style="color:#aaa"><td></td><td>MBL</td>` +
      (drop ? '<td>tepe</td><td>tepe / ağırlık</td><td>durum</td>' : '<td>gerilim</td><td>uzama</td><td>tepe</td>') + '</tr>';
    let grounded = false;
    for (const r of ropes) {
      const c = r.chain, [T] = maxTension(c);
      const L = c.ropeLength();
      const broke = c.brokeAt >= 0;
      let state = '';
      if (broke) state = '<span style="color:#f77"><b>KOPTU</b></span>';
      else if (r.weightNode >= 0 && kgNow > 0.05 && c.x[3 * r.weightNode + 1] <= c.nodeR[r.weightNode] + 1e-3) { state = '<i>yerde</i>'; grounded = true; }
      html += `<tr><td><b>${r.name}</b></td><td>${kN(r.mat.mbl)}</td>`;
      if (drop) {
        html += `<td><b>${kN(c.peak)}</b> <span style="color:#999">(%${(100 * c.peak / r.mat.mbl).toFixed(0)})</span></td>` +
          `<td>${(c.peak / weightN).toFixed(1).replace('.', ',')}×</td><td>${state || (dropIn >= 0 ? '' : `tuttu, uzama %${(100 * (L / r.len - 1)).toFixed(0)}`)}</td>`;
      } else {
        html += broke ? `<td colspan="2">${state}</td>` :
          `<td>${kN(T)} <span style="color:#999">(%${(100 * T / r.mat.mbl).toFixed(0)})</span></td><td>%${(100 * (L / r.len - 1)).toFixed(1)} ${state}</td>`;
        html += `<td>${kN(c.peak)}</td>`;
      }
      html += '</tr>';
    }
    html += '</table><span style="color:#999">kN · MBL: kopma yükü · ' + (drop
      ? 'Aynı enerjiyi uzayan ip uzun yolda, düşük kuvvetle durdurur; sert çelik kısa yolda durdurmaya çalışır ve tepe kuvveti ağırlığın onlarca katına çıkar.'
      : 'Ağırlığı artırınca ipler kopma yüklerine göre sırayla kopar; aynı ağırlıkta uzama ve salınım farkı malzemeden gelir.') +
      (drop && grounded ? ' "Yerde": ip ağırlığı durduramadan yere kadar uzadı (kordonda %140 uzamanın üstü modelin bilinen boşluğu).' : '') + '</span>';
    return html;
  }

  // pole scene: the turn of the rope round the pole, the tension on its stake side and its free
  // side, and the most the friction can hold between them
  function poleStats(c: AnyChain, mat: RopeMaterial) {
    // the turn round the pole: the turn of the rope's chords (seen from above) at the nodes on it.
    // A wrapped segment's arc is in it too (its chord cuts the pole), so this needs no wrap state,
    // which the GPU chain does not read back (it showed 0.4 turns for a coil of 1.2)
    const X = c.x, near = (i: number) => Math.hypot(X[3 * i] - POLE.x, X[3 * i + 2] - POLE.y) < POLE.r + c.nodeR[i] + 0.3 * c.radius;
    let phi = 0, k0 = -1, k1 = -1;
    for (let i = 1; i < c.n - 1; i++) {
      if (!near(i) || c.broken[i - 1] || c.broken[i]) continue;
      if (k0 < 0) k0 = i;
      k1 = i;
      const o = 3 * i, ax = X[o] - X[o - 3], az = X[o + 2] - X[o - 1], bx = X[o + 3] - X[o], bz = X[o + 5] - X[o + 2];
      phi += Math.abs(Math.atan2(ax * bz - az * bx, ax * bx + az * bz));
    }
    let html = `<br>direk: çap ${(200 * POLE.r).toFixed(0)} cm, sürtünme μ ${num(POLE.mu, 2)} · `;
    if (k0 < 0) return html + 'ip direğe değmiyor. İpin ucunu tutup direğin etrafında dolaştır ya da savur.';
    // the sides a little off the pole: the corner where the rope leaves it holds friction too
    const Ta = c.tension[Math.max(k0 - 3, 0)], Tb = c.tension[Math.min(k1 + 3, c.n - 2)], q = Math.exp(POLE.mu * phi);
    html += `dolama <b>${(phi * 180 / Math.PI).toFixed(0)}°</b> (${num(phi / (2 * Math.PI), 2)} tur)<br>` +
      `kazık tarafı ${kN(Ta)} kN · uç tarafı ${kN(Tb)} kN` +
      (Math.min(Ta, Tb) > 2 ? ` · oran <b>${num(Math.max(Ta, Tb) / Math.min(Ta, Tb), 1)}</b>` : '') +
      ` · sürtünmenin tutabileceği en çok oran e<sup>μφ</sup> = <b>${num(q, 1)}</b>`;
    void mat;
    return html;
  }

  function updateStats() {
    kgv.textContent = `${scenario === 'cut' ? kgNow.toFixed(0) : sliderKg()} kg`;
    if (MULTI(scenario)) { stats.innerHTML = compareStats(); return; }
    const { chain, mat, weightNode } = ropes[0];
    const [Tmax, kmax] = maxTension(chain);
    const rest = ropes[0].len;
    const L = chain.ropeLength();
    const weightN = kgNow * G;
    let html = `<b>${mat.label}</b> · kopma yükü (MBL) ${kN(mat.mbl)} kN` +
      (mat.branch ? ` · ${chain instanceof GpuChain ? 'GPU' : 'CPU'}` : '') + '<br>' +
      `gerilim (en yüksek) <b>${kN(Tmax)} kN</b> (MBL'nin %${(100 * Tmax / mat.mbl).toFixed(0)}'i, segment ${kmax})` +
      ` · tepe ${kN(chain.peak)} kN<br>` +
      `boy ${L.toFixed(3)} m · uzama %${(100 * (L / rest - 1)).toFixed(1)}`;
    if (scenario === 'bar') {
      // tension on each side of the bar: anchor side (first segment), weight side (last)
      html += `<br>çubuk: ağırlık tarafı ${kN(chain.tension[chain.n - 2])} kN · bağlı uç tarafı ${kN(chain.tension[0])} kN`;
      // the run of segments on the bar (strength factor < 1) and its wrap, from the directions of
      // the segments before and after it; the expected break over the bar against the straight
      // rope is the bend efficiency at this D/d and wrap (the factor of each segment is lower:
      // it also carries the weakest-link size correction)
      let k0 = -1, k1 = -1;
      for (let k = 0; k < chain.n - 1; k++) if (!chain.broken[k] && chain.bendFactor[k] < 1) { if (k0 < 0) k0 = k; k1 = k; }
      if (mat.bendEff && k0 > 0 && k1 < chain.n - 2) {
        const X = chain.x, dir = (k: number) => [X[3 * k + 3] - X[3 * k], X[3 * k + 4] - X[3 * k + 1]];
        const [ax, ay] = dir(k0 - 1), [bx, by] = dir(k1 + 1);
        const wrap = Math.abs(Math.atan2(ax * by - ay * bx, ax * bx + ay * by));
        const Dd = 2 * BAR.r / mat.diameter;
        const e = bendEfficiency(mat.bendEff, Dd, wrap);
        html += `<br>çubukta bükülme: D/d ${Dd.toFixed(1)}, sarma ${(wrap * 180 / Math.PI).toFixed(0)}° · ` +
          `beklenen kopma ≈ ${kN(e * mat.mbl)} kN (düz ip × ${e.toFixed(2)})`;
      }
    }
    if (scenario === 'pole') html += poleStats(chain, mat);
    if (weightNode >= 0) {
      html += ` · ağırlık ${kgNow.toFixed(0)} kg (${kN(weightN)} kN)`;
      if (chain.x[3 * weightNode + 1] <= chain.nodeR[weightNode] + 1e-3) html += ' · <i>yerde</i>';
    }
    if (chain.held >= 0) {
      const F = chain.handForce();
      html += `<br>el ${kN(F)} kN` + (F >= 0.98 * chain.handMaxForce ? ' · <i>ip elde kayıyor (bir insanın çekebileceği en çok)</i>' : '');
    }
    if (chain.brokeAt >= 0) {
      const at = (100 * (chain.brokeAt + 0.5) / (chain.n - 1)).toFixed(0);
      const from = scenario === 'hang' ? 'üst uçtan' : 'sol uçtan';
      html += `<br><span style="color:#f77"><b>KOPTU</b> · segment ${chain.brokeAt} (${from} ipin %${at}'inde), tepe gerilim ${kN(chain.peak)} kN</span>`;
    }
    if (mat.branch) {
      // learned law: say when a segment has gone past the strains seen in training, and the
      // known gaps of the model
      let emax = 0;
      for (let k = 0; k < chain.n - 1; k++) if (!chain.broken[k] && chain.epsMax[k] > emax) emax = chain.epsMax[k];
      if (mat.trainedStrain && emax > mat.trainedStrain) {
        html += `<br><span style="color:#fc6">⚠ eğitim aralığının dışında: en büyük uzama %${(100 * emax).toFixed(1)}` +
          ` (eğitimde en çok %${(100 * mat.trainedStrain).toFixed(1)}), sonuç tahmini</span>`;
      }
      if (mat.caveat) html += `<br><span style="color:#999">not: ${mat.caveat}</span>`;
    }
    stats.innerHTML = html;
  }

  return {
    render(dt: number) {
      if (scenario === 'bungee') {
        if (bungee) bungee.render(dt); else renderer.render(scene, camera);
        return;
      }
      // weights ramp to the slider value over ~1 s, so adding one is not a sudden drop
      const target = ropes[0].weightNode >= 0 ? sliderKg() : 0;
      pick(dt);
      const ds = dt / slowBy;   // loads rise with the scene's time
      if (dropIn >= 0) {
        dropIn -= dt;
        if (dropIn < 0) for (const r of ropes) r.chain.pin(r.weightNode, false);
      }
      if (scenario === 'cut') {
        // raise the weight until both ropes broke (or 1.3 x MBL); note the load at each break
        for (const r of ropes) if (r.chain.brokeAt >= 0 && r.breakN === undefined) r.breakN = kgNow * G;
        const top = 1.3 * ropes[0].mat.mbl / G;
        if (ropes.some((r) => r.chain.brokeAt < 0) && kgNow < top) {
          kgNow = Math.min(top, kgNow + top / CUT_RAMP * ds);
          for (const r of ropes) r.chain.hang(r.weightNode, kgNow);
        }
      } else if (!DROPS(scenario) && scenario !== 'tow' && Math.abs(target - kgNow) > 0.01) {
        kgNow += Math.sign(target - kgNow) * Math.min(Math.abs(target - kgNow), Math.max(5, target, kgNow) * ds * 0.5);
        for (const r of ropes) if (r.weightNode >= 0) r.chain.hang(r.weightNode, kgNow);
      }
      acc = Math.min(acc + dt, 0.1);
      const h = 1 / 60;
      const hs = (DROPS(scenario) ? h / DROP_SLOW : h) / slowBy;   // simulated time per frame
      const t0 = simT;
      // each rope keeps out of the other ropes' boxes (where they are at the frame start; on the
      // GPU the read-back positions, a frame or two old)
      if (ropes.length > 1) for (const r of ropes) {
        const ob: number[] = [];
        for (const o of ropes) {
          if (o === r || o.weightNode < 0 || kgNow <= 0.05) continue;
          const x = o.chain.x, i = o.weightNode;
          ob.push(x[3 * i], x[3 * i + 1] - o.chain.boxDrop(i), x[3 * i + 2], o.chain.nodeR[i]);
        }
        r.chain.obstacles = ob;
      }
      while (acc >= h) {
        stepHook?.(simT); moveHand(hs);
        if (scenario === 'tow') driveVehicle(hs);
        for (const r of ropes) r.chain.step(hs);
        acc -= h; simT += hs;
      }
      if (scenario === 'tow') {
        truck.position.x = towX;
        // the camera follows along x: the middle between the vehicle and the blocks
        let bx = 0;
        for (const r of ropes) bx += r.chain.x[3 * r.weightNode] / ropes.length;
        const dx = (towX + bx) / 2 + TOW_VIEW_X - TOW_MID0 - controls.target.x;
        camera.position.x += dx; controls.target.x += dx;
        sun.position.x += dx; sun.target.position.x += dx; sun.target.updateMatrixWorld();
        // over 0.25 s: the GPU positions are read back a frame or two late, unevenly
        for (const r of ropes) {
          const x = r.chain.x[3 * r.weightNode];
          if (!r.bSample) r.bSample = [simT, x];
          else if (simT - r.bSample[0] >= 0.25) {
            r.blockVmax = Math.max(r.blockVmax ?? 0, (x - r.bSample[1]) / (simT - r.bSample[0]));
            r.bSample = [simT, x];
          }
        }
      }      // rebound of each weight after the catch (drop scenes, once let go)
      if (DROPS(scenario) && dropIn < 0) for (const r of ropes) {
        const y = r.chain.x[3 * r.weightNode + 1];
        if (r.chain.peak < 50 || r.chain.brokeAt >= 0) continue;
        if (!r.low) { if (y < r.yLow) r.yLow = y; else if (y > r.yLow + 3e-3) r.low = true; }
        else r.yUp = Math.max(r.yUp, y);
      }
      frameSim = simT - t0;
      draw();
      updateStats();
      controls.update();
      renderer.render(scene, camera);
      drawCloseup(dt);
    },
    resize() { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); bungee?.resize(); },
  };
}
