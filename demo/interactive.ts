// Interactive rope preview: gravity, ground and bar contact, mouse drag / throw, hanging
// weights, weakest-link breaking. Classic physics with the calibrated rope-level laws
// (demo/rope/materials.ts), or the learned rope networks (demo/rope/learned.ts, on the GPU when
// it allows). The "compare" scene hangs the four learned ropes side by side under one weight.
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Chain, G, weakest, weightSide } from './rope/chain';
import { CUTS, MATERIALS, RopeMaterial, bendEfficiency } from './rope/materials';
import { loadLearnedMaterials } from './rope/learned';
import { GpuChain, initGpu } from './rope/gpuChain';
import { processorIsFaster } from './rope/trial';
import { stepTogether } from './rope/ropeContacts';
import { RopeMesh, lookOf } from './rope/ropeMesh';
import { dropShape } from './rope/dropShape';
import { HITCH_Y, towShape } from './rope/towShape';
import { Closeup, Fray } from './closeup';
import { createBungee, type Bungee } from './bungee/scene';
import { createWall } from './wall/scene';
import { LABELS, type Scenario } from './labels';
import { hashKey, type Nav } from './nav';
import { perf } from './perf';
import { veil } from './veil';
import { MassPlates, keepInside, loadWorkshop, type Stand, type Workshop } from './workshop';
import { chips, kv, loadBar, num, ropePicker, syncChips } from './ui';

const N = 81;            // nodes
const LENGTH = 2.0;      // m
const BEAM_Y = 3.2;   // high enough that a heavy block on a stretched nylon rope stays off the ground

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
const DROP_FALLS: [number, string][] = [[0.5, '0.5 m'], [0.25, '0.25 m'], [1.0, '1 m']];
const DROP_HOLD = 0.8;   // s
// The drop runs in slow motion: the catch lasts milliseconds, and at the preview's 1/60 s frame
// (24 substeps, 0.7 ms) the peak is off (CPU chain, 81 kg, 0.5 m on 1 m: polyester 6.3 kN
// against 8.6 converged, a steel rope 66 kN against ~30). A quarter of the frame per frame gives
// the converged peaks (tools/drop_scene.ts at 240 / 1200 Hz: nylon 5.88 / 5.86, polyester
// 8.58 / 8.58 kN) at the same cost per frame.
// The drop ropes have half the segments of the others. The mass a taut node is given to keep the
// chain stable (Chain.scaleMasses) grows as 1 / L0 per segment: with 81 nodes a caught steel rope
// carried 21 kg of it beside its 81 kg weight, and its peak wandered from 21 to 28 kN with the way
// the slack hung (at 60 Hz: 344 kg, 23-42 kN); with 41 nodes 6 kg and 29.5-31 kN, against 29-33 of
// far finer steps without it. Nylon 5.9 and polyester 8.6 kN either way.
const DROP_SLOW = 4;
// the speed to pick for them: steps of that size per picture
const DROP_SPEEDS: [number, string][] = [[1, '4× slower'], [2, '2× slower'], [4, 'Real time']];
const DROP_N = 41;
// four ropes that can touch share one GPU workgroup of 256 nodes (src/gpu/chainGPU.ts)
const COMPARE_N = 61;
// the compare scene, left to right
const COMPARE: [string, string][] = [
  ['nylon_learned', 'nylon'], ['polyester_learned', 'polyester'], ['steel_learned', 'steel'], ['shockcord_learned', 'shock cord'],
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
const POLE_FRAME = [[POLE_STAKE[0], 0.3, POLE_STAKE[1]], [0.75, 0, 0.3], [0.3, 0, 0.75], [0, 1.0, 0]];   // to be seen at the start
const COIL_X = 0.3;   // the coil's middle, x
/** The rope as it lies at the start: from the stake past the pole into a flat coil, whose turns do not
 *  touch, the free end inside. Points x, z.
 *  The ropes are straight at rest, so a loose coil springs open (steel jumped 2.5 m). The coil is
 *  held on the ground, as if tied, until the rope is taken (untie). */
function poleCoil(): number[][] {
  const cx = COIL_X, ro = 0.14, cz = POLE_STAKE[1] + ro, pitch = 0.018, ds = 0.004;
  const pts = [[POLE_STAKE[0], POLE_STAKE[1]]];
  let r = ro, a = 0, s = cx - POLE_STAKE[0];
  for (; s < POLE_LENGTH + 0.05; s += ds) {
    pts.push([cx + r * Math.sin(a), cz - r * Math.cos(a)]);
    r -= pitch * ds / (2 * Math.PI * r); a += ds / r;
  }
  return pts;
}
// tow scene: a vehicle pulls three steel blocks (sleds, ground friction 0.6) on 4 m ropes lying
// slack on the ground (TOW_SLACK more rope than the straight way); it waits TOW_HOLD s, speeds up
// at TOW_ACC to the picked speed, runs TOW_RUN m and stops. The hitch is the hand mechanism made
// rigid (a vehicle does not give). 60 Hz is enough here: tools/tow_scene.ts at 60 / 240 Hz gives
// peaks within 1-5 % (500 kg at 2 m/s: nylon 7.67 / 7.55, steel 28.7 / 27.4 kN).
const TOW_LENGTH = 4.0, TOW_SLACK = 0.5, TOW_HOLD = 1.0, TOW_ACC = 3, TOW_RUN = 7, TOW_X0 = -1.0;
const TOW_SPEEDS: [number, string][] = [[2, '2 m/s'], [1, '1 m/s'], [3, '3 m/s']];
// The shock cord is left out: it cannot drag a block heavier than ~240 kg (its MBL over the
// friction), and it would stretch past 140 %, the learned model's known gap (open item 1), where
// it held 0.1 kN at 150 % instead of breaking. Defaults: 306 kg at 2 m/s, where tools/tow_scene.ts
// gives nylon 4.9, polyester 6.8 and steel 23.1 kN (steel broke with 3 of 4 strength draws).
// the camera follows the middle between the vehicle and the blocks (TOW_MID0 at the start) and
// looks left of it, so the scene is clear of the panel on the left of the screen
const TOW_MID0 = TOW_X0 - TOW_LENGTH / 2, TOW_VIEW_X = TOW_MID0 - 1.3;
const TOW_ROPES = [['nylon_learned', 'nylon'], ['polyester_learned', 'polyester'], ['steel_learned', 'steel']] as const;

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
  chain: AnyChain; mat: RopeMaterial; fray: Fray; mesh: RopeMesh; weight: THREE.Object3D; weightNode: number;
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

export async function startInteractive(renderer: THREE.WebGPURenderer, ui: HTMLElement, nav: Nav) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x15171a);
  const camera = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, 0.01, 100);
  camera.position.set(2.2, 2.0, 4.8);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.zoomToCursor = true;
  controls.target.set(0, 1.5, 0);
  controls.update();
  // lighting: the workshop's baked light (demo/workshop.ts), what the props reflect of it, and one lamp
  // with shadows on the floor and the board
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const SUN_AT = [3.9, 6.1, 7.2] as const;      // from the lamp rig the room was baked with
  const sun = new THREE.DirectionalLight(0xffecd2, 6.5);
  sun.position.set(...SUN_AT);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -3.5, right: 3.5, top: 5.2, bottom: -2.5, near: 1, far: 16 });
  sun.shadow.bias = -0.0004; sun.shadow.normalBias = 0.01;
  scene.add(sun);
  // a plain floor until the workshop is loaded
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), new THREE.MeshBasicMaterial({ color: 0x1c1e21 }));
  floor.rotation.x = -Math.PI / 2;
  scene.add(floor);

  // bar scenario: rope tied to a post at ANCHOR, over the bar, weight on the other end; the
  // friction on the bar makes the two sides differ (capstan: T_high / T_low <= e^(mu theta)).
  // The anchor sits high so the hanging side is the longer one: with a ground anchor the
  // longer anchor side pulled the rope over the bar while the weight was still ramping in,
  // and the weight then fell back and was caught by the rope (a real, but unwanted, shock load
  // that snaps a steel rope: a stiff rope arresting a falling mass sees many times its weight).
  // bar diameters to pick: thin ones (a carabiner) are thinner than a segment; the chain wraps
  // those segments round the bar (Chain.wrapSide)
  const BAR_DIAMETERS: [number, string][] = [[0.06, '6 cm'], [0.02, '2 cm'], [0.01, '1 cm (carabiner)']];
  // bar heights to pick: a heavy weight stretches the rope down to the floor under a low bar
  const BAR_HEIGHTS: [number, string][] = [[2.4, '2.4 m'], [3.2, '3.2 m'], [4.0, '4 m']];
  const BAR_MODEL_Y = 2.4;                       // the workshop's trestles as modelled
  const BAR = { x: 0, y: 3.2, r: 0.03, z0: -0.6, z1: 0.6, mu: 0.25 };
  const ANCHOR = [-0.8, BAR.y - 0.4];            // the tie post goes up with the bar
  const BAR_LENGTH = 2.6;
  // the shock cord more than doubles its length: shorter pieces of it keep the weight off the floor
  const CORD_LENGTH: Partial<Record<Scenario, number>> = { hang: 1.2, bar: 1.6 };
  const POST_X = 0.9;     // span scenario: the posts
  // the bar itself is drawn here, as its diameter changes; everything else comes with the workshop
  const bar = new THREE.Mesh(new THREE.CylinderGeometry(BAR.r, BAR.r, 1.5, 40), new THREE.MeshStandardMaterial({ color: 0xb9babb, metalness: 1, roughness: 0.28 }));
  bar.rotation.x = Math.PI / 2; bar.position.set(BAR.x, BAR.y, 0);
  bar.castShadow = bar.receiveShadow = true;
  scene.add(bar);

  // ropes: a pool of smooth tubes and weight blocks (one in use, four in the compare scene)
  const massPlates = new MassPlates(), plainBox = new THREE.BoxGeometry(1, 1, 1), plainMat = new THREE.MeshStandardMaterial({ color: 0x3a4048 });
  const pool = COMPARE.map(() => {
    const meshes = new Map([N, COMPARE_N, DROP_N].map((n) => [n, new RopeMesh(n - 1)]));   // by nodes; one of them shows
    const weight = new THREE.Group();        // fills a 1 m cube, scaled to the block's side
    weight.add(new THREE.Mesh(plainBox, plainMat));
    weight.visible = false;
    for (const m of meshes.values()) { m.mesh.visible = false; scene.add(m.mesh); }
    const fray = new Fray();
    scene.add(weight, fray.group);
    return { meshes, weight, fray };
  });
  // the workshop: loaded with the first scene that shows it (the bungee jump does without)
  let shop: Workshop | null = null, shopLoading = false, shopFailed = false;
  let stand: Stand = null, tiedAt: number[] = [];
  function needShop() {
    shop?.show(stand, tiedAt); shop?.tug(towX); shop?.raiseBar(BAR.y - BAR_MODEL_Y);
    if (shop || shopLoading) return;
    shopLoading = true;
    loadWorkshop(renderer, scene, { beamY: BEAM_Y, postX: POST_X, anchor: ANCHOR, stake: POLE_STAKE }).then((w) => {
      shop = w;
      scene.remove(floor);
      for (const q of pool) { q.weight.clear(); q.weight.add(w.weight.clone(), massPlates.plates()); }
      w.show(stand, tiedAt); w.tug(towX); w.raiseBar(BAR.y - BAR_MODEL_Y);
      wall.dress(w, massPlates);
    }).catch((e) => { shopFailed = true; console.error('workshop', e); });      // the ropes work without it
  }
  const grabMark = new THREE.Mesh(new THREE.SphereGeometry(0.025, 16, 12),
    new THREE.MeshBasicMaterial({ color: 0xe0b060 }));
  grabMark.visible = false;
  scene.add(grabMark);

  ui.innerHTML = `
    <h1 id="ttl"></h1><button class="fold" type="button" title="close / open the panel" aria-label="close / open the panel">–</button><p class="lead" id="lead"></p>
    <select id="scn" class="src"></select><select id="mat"></select>
    <div class="opt"><span class="dim">Bar diameter</span><select id="barD"></select></div>
    <div class="opt"><span class="dim">Bar height</span><select id="barH"></select></div>
    <div class="opt"><span class="dim">Fall height</span><select id="fall"></select></div>
    <div class="opt"><span class="dim">Speed</span><select id="pace"></select></div>
    <div class="opt"><span class="dim">Cut</span><select id="cutSel" style="width:100%;margin:4px 0 10px"></select></div>
    <div class="opt"><span class="dim">Speed of the tug</span><select id="speed"></select></div>
    <div id="bungeeUi" style="display:none"></div><div id="wallUi" style="display:none"></div><div id="std">
    <div class="slide" id="kgRow"><div><span class="dim" id="kgl">Weight</span><b id="kgv"></b></div><input id="kg" type="range" min="0" max="100" step="0.5" value="30" aria-label="Weight"><small id="kgm" class="dim"></small></div>
    <div class="act"><button id="redrop" class="go" type="button" title="lift the weight to the same place and drop it again; the rope keeps its loading history">Drop again</button><button id="reset" type="button">Start over</button></div>
    <div class="tint"><label title="colour the rope by tension over local strength"><input id="heat" type="checkbox"> Show tension in colour</label>
      <div class="legend" id="legend" style="display:none"><span>no load</span><span class="bar"></span><span>break</span></div></div>
    <div id="stats"></div>
    <details><summary>View and computing</summary><div class="sw-list">
      <label title="at the top right: the point nearest to breaking"><input id="close" type="checkbox" checked> Close-up</label>
      <label title="time slows down near and at a break, with finer steps of the physics"><input id="slowmo" type="checkbox" checked> Slow motion at a break</label>
      <label id="gpuRow" title="learned materials on the graphics card"><input id="gpu" type="checkbox" checked> Compute on the GPU</label></div></details>
    <details><summary>How is it computed?</summary><p id="note"></p></details></div>`;
  const matSel = ui.querySelector<HTMLSelectElement>('#mat')!;
  const scnSel = ui.querySelector<HTMLSelectElement>('#scn')!;
  const kgIn = ui.querySelector<HTMLInputElement>('#kg')!;
  const kgv = ui.querySelector<HTMLSpanElement>('#kgv')!;
  const stats = ui.querySelector<HTMLDivElement>('#stats')!;
  const ALL = [...MATERIALS, ...(await loadLearnedMaterials())];
  // learned materials run on the GPU when it allows the chain kernel (else the CPU chain)
  const gpuCtx = await initGpu();
  let gpuReady = !gpuCtx;
  void gpuCtx?.ready.then(() => { gpuReady = true; });
  const gpuIn = ui.querySelector<HTMLInputElement>('#gpu')!;
  if (!gpuCtx) ui.querySelector<HTMLElement>('#gpuRow')!.style.display = 'none';
  for (const m of ALL) matSel.add(new Option(m.label, m.key));
  for (const l of LABELS) scnSel.add(new Option(l.name, l.key));
  const barSel = ui.querySelector<HTMLSelectElement>('#barD')!;
  for (const [d, l] of BAR_DIAMETERS) barSel.add(new Option(l, String(d)));
  const barHSel = ui.querySelector<HTMLSelectElement>('#barH')!;
  for (const [d, l] of BAR_HEIGHTS) barHSel.add(new Option(l, String(d)));
  barHSel.value = String(BAR.y);
  const fallSel = ui.querySelector<HTMLSelectElement>('#fall')!;
  for (const [d, l] of DROP_FALLS) fallSel.add(new Option(l, String(d)));
  const paceSel = ui.querySelector<HTMLSelectElement>('#pace')!;
  for (const [v, l] of DROP_SPEEDS) paceSel.add(new Option(l, String(v)));
  /** Steps per picture; the drop scenes' own slow motion, 1 / speed. */
  const pace = () => (DROPS(scenario) ? Number(paceSel.value) : 1), dropSlow = () => DROP_SLOW / pace();
  /** At real speed nothing slows down by itself. */
  const realTime = () => DROPS(scenario) && dropSlow() <= 1;
  const slowNote = () => (dropSlow() > 1 ? `${dropSlow()}× slow motion` : rate < 0.93 ? `${Math.round(100 * rate)}% of real time: more than this computer can do` : 'real time');
  const redropBtn = ui.querySelector<HTMLButtonElement>('#redrop')!;
  const speedSel = ui.querySelector<HTMLSelectElement>('#speed')!;
  for (const [v, l] of TOW_SPEEDS) speedSel.add(new Option(l, String(v)));
  const cutSel = ui.querySelector<HTMLSelectElement>('#cutSel')!;
  // the cuts the fibre-level tests have for the picked rope
  function fillCuts() {
    const list = CUTS[matSel.value.replace(/_learned$/, '')] ?? [];
    const keep = cutSel.selectedIndex;
    cutSel.innerHTML = '';
    for (const [i, o] of list.entries()) cutSel.add(new Option(o.label, String(i)));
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
    const to = !slowIn.checked || realTime() ? 1 : broke && brokeFor < BREAK_SHOW ? pace() * (brokeFor < 0.7 ? SLOW_FIRST(scenario) : SLOW_BREAK)
      : risk > at && near < NEAR_MAX ? pace() * (risk > 0.993 ? SLOW_FIRST(scenario) : SLOW_NEAR) : 1;
    // down at once, back up over half a second
    slowBy = to >= slowBy ? to : Math.max(to, slowBy * Math.exp(-dt / 0.2));
  }
  function drawCloseup(dt: number) {
    const r = broke ?? riskRope;
    closeup.show(closeIn.checked && !!r && (!!broke || risk > (closeup.on ? 0.08 : 0.12)));
    if (!closeup.on || !r) return;
    const k = broke ? r.chain.brokeAt : riskSeg, i = ropes.indexOf(r);
    const total = slowBy * (DROPS(scenario) ? dropSlow() : 1);
    closeup.aim(String(i), r.chain, k, r.visR, camera.position, risk, !!broke, r.name, total, dt);
    const mark = cutMark.visible;
    cutMark.visible = false;
    closeup.render(renderer, scene);
    cutMark.visible = mark;
  }
  const heatIn = ui.querySelector<HTMLInputElement>('#heat')!;
  const legend = ui.querySelector<HTMLDivElement>('#legend')!;
  heatIn.onchange = () => {
    for (const p of pool) for (const q of p.meshes.values()) q.setHeat(heatIn.checked);
    legend.style.display = heatIn.checked ? '' : 'none';
  };

  // Weight slider: quadratic, from 0 to a little past what breaks the picked rope. The learned shock cord
  // ends at its trained stretch (140 %, reached by some 5 kg set down on it); beyond it gives way without end.
  const isCord = () => matSel.value.startsWith('shockcord');
  function weightRange(): number {
    if (scenario === 'drop') return 300;
    if (scenario === 'tow' || scenario === 'compare') return 2500;
    if (isCord()) return scenario === 'classic' ? 3 : 5;
    if (scenario === 'classic') return 300;
    return Math.ceil(1.15 * ALL.find((m) => m.key === matSel.value)!.mbl / G / 100) * 100;
  }
  let kgMax = 2500, kgKind = '';
  const sliderKg = () => { const v = kgMax * (Number(kgIn.value) / 100) ** 2; return kgMax < 20 ? Math.round(10 * v) / 10 : Math.round(v); };
  const setKg = (kg: number) => { kgIn.value = String(100 * Math.sqrt(kg / kgMax)); };
  /** The slider's range for the scene and rope. Another rope keeps the slider's place, so the load stays
   *  the same share of what the rope carries; another kind of scene starts at its own weight. */
  function setWeightRange() {
    kgMax = weightRange();
    const kind = scenario === 'classic' && isCord() ? 'cord drop' : DROPS(scenario) ? 'drop' : scenario === 'tow' || scenario === 'compare' ? scenario : 'one';
    if (kind !== kgKind) {
      kgKind = kind;
      if (kind === 'drop') setKg(81);            // a person
      else if (kind === 'cord drop') setKg(1);
      else if (kind === 'tow') setKg(306);
      else kgIn.value = '30';
    }
    const mat = ALL.find((m) => m.key === matSel.value)!, kg = Math.round(mat.mbl / G / 10) * 10;
    ui.querySelector('#kgm')!.textContent = scenario === 'cut' ? '' : kind !== 'one' ? `up to ${kgMax} kg`
      : isCord() ? `up to ${kgMax} kg: more would ${scenario === 'span' ? 'reach the floor' : 'stretch the cord past the range the model knows'}`
      : `up to ${kgMax} kg; this rope breaks near ${kg} kg in a straight pull`;
  }
  let ropes: Rope[] = [], scenario: Scenario = 'hang', heldRope: Rope | null = null;
  let kgNow = 0, seed = 1, lastScenario: Scenario = 'hang';
  let nextStats = 0;
  let dropIn = -1;   // s until the drop scene lets its weights go (< 0: not waiting)
  let towX = TOW_X0, towV = 0, towIn = -1;   // tow scene: vehicle position, speed, s until it starts

  function makeRope(mat: RopeMaterial, pts: number[][], slot: number, name: string, len: number, weightNode: number,
    setup: (c: Chain) => void): Rope {
    const cpu = new Chain(mat, pts, seed++);
    const visR = Math.max(mat.diameter, 0.006);   // drawn at 2x the real radius so thin ropes stay visible
    cpu.selfGap = 2 * visR;                       // and kept that far from itself, so its turns do not sink into each other
    setup(cpu);
    // (the classic law has no GPU form, and the two ropes of its scene can touch: both on the CPU)
    const chain = gpuCtx && gpuIn.checked && mat.branch && scenario !== 'classic' ? new GpuChain(gpuCtx, cpu) : cpu;
    const { weight, fray } = pool[slot], mesh = pool[slot].meshes.get(pts.length)!;
    mesh.setLook(lookOf(mat.key), visR / (mat.diameter / 2));
    mesh.mesh.visible = true;
    fray.setLook(lookOf(mat.key));
    return { chain, mat, fray, mesh, weight, weightNode, visR, len, name, peaks: [], yLow: Infinity, yUp: -Infinity, low: false };
  }

  // a drop rope: hanging in the slack start shape at x0, the weight held until dropIn runs out
  function makeDropRope(mat: RopeMaterial, x0: number, slot: number, name: string) {
    const start = dropShape(x0, BEAM_Y, DROP_LENGTH, Number(fallSel.value), DROP_N);
    const r = makeRope(mat, start, slot, name, DROP_LENGTH, DROP_N - 1, (c) => {
      c.pin(0); c.pin(DROP_N - 1); c.hang(DROP_N - 1, kgNow);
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
  let bungee: Bungee | null = null, bungeeLoading = false, bungeeFailed = false;
  const empty = new THREE.Scene();                  // shown while it loads
  empty.background = new THREE.Color(0x0e1a1e);
  const bungeeUi = ui.querySelector<HTMLDivElement>('#bungeeUi')!, stdUi = ui.querySelector<HTMLDivElement>('#std')!;
  const OWN_UI = ['mat', 'barD', 'barH', 'fall', 'pace', 'cutSel', 'speed', 'redrop', 'reset'];   // the controls of this file's scenes
  function showBungee(on: boolean) {
    bungeeUi.style.display = on ? '' : 'none';
    stdUi.style.display = on ? 'none' : '';
    for (const id of OWN_UI) ui.querySelector<HTMLElement>(`#${id}`)!.style.display = on ? 'none' : '';
    controls.enabled = !on;
    if (!on) { bungee?.leave(); return; }
    if (bungee) { bungee.enter(); return; }
    if (bungeeLoading) return;
    bungeeLoading = true; bungeeFailed = false;
    bungeeUi.textContent = 'Loading the canyon…';
    createBungee(renderer, bungeeUi, ALL).then((b) => {
      bungee = b;
      if (scenario === 'bungee') b.enter();
    }).catch((e) => { bungeeLoading = false; bungeeFailed = true; bungeeUi.textContent = `The bungee scene could not be loaded: ${e}`; });
  }

  // the break wall: many ropes with a solver and a panel of their own (demo/wall/), in this file's workshop
  const wallUi = ui.querySelector<HTMLDivElement>('#wallUi')!, wall = createWall(scene, wallUi, ALL, gpuCtx);
  function showWall() {
    ropes = []; heldRope = null; tiedAt = []; stand = 'rack';
    wallUi.style.display = ''; stdUi.style.display = 'none';
    for (const id of OWN_UI) ui.querySelector<HTMLElement>(`#${id}`)!.style.display = 'none';
    grabMark.visible = cutMark.visible = bar.visible = false;
    sunHome(3.5);
    if (lastScenario !== 'wall') {
      camera.fov = 50; camera.updateProjectionMatrix();   // the room is no deeper
      camera.position.set(1.2, 2.1, 6.0); controls.target.set(0, 1.75, 0); controls.update();
      fitNext = [[-2.95, 3.6, 1.4], [2.95, 3.6, 1.4], [-2.9, 0, 1.4], [2.9, 0, 1.4]];
    }
    lastScenario = 'wall';
    needShop();
    wall.enter();
  }
  /** The lamp where the room was baked with it, its shadows over `reach` m to each side. */
  function sunHome(reach: number) {
    sun.position.set(...SUN_AT); sun.target.position.set(0, 0, 0); sun.target.updateMatrixWorld();
    Object.assign(sun.shadow.camera, { left: -reach, right: reach }); sun.shadow.camera.updateProjectionMatrix();
  }

  /** Title and options of the picked scene. */
  function showLabels() {
    const l = LABELS.find((q) => q.key === scenario)!;
    ui.querySelector('#ttl')!.textContent = l.title; ui.querySelector('#lead')!.textContent = l.lead;
    ui.querySelectorAll<HTMLElement>('.opt').forEach((o) => { o.style.display = o.querySelector('select')!.style.display; });
    ui.querySelector<HTMLElement>('#kgRow')!.style.display = ropes.length && ropes[0].weightNode < 0 ? 'none' : '';
    ui.querySelector<HTMLElement>('#kgl')!.textContent = scenario === 'cut' ? 'Weight (rises by itself)' : 'Weight';
    kgIn.style.display = scenario === 'cut' ? 'none' : '';
    nav.set(scenario); syncChips(); nextStats = 0;
  }
  /** The panel covers the left of the screen, on a narrow one its upper half: the picture moves over. */
  function frameView() {
    const shut = ui.classList.contains('shut'), open = innerWidth > 700 && !shut;
    camera.setViewOffset(innerWidth, innerHeight, open && scenario !== 'tow' ? -Math.min(150, innerWidth * 0.12) : 0, innerWidth <= 700 && !shut ? -0.22 * innerHeight : 0, innerWidth, innerHeight);
  }

  /** Moves the camera straight back until all points are in the free part of the picture. */
  function fitView(points: number[][]) {
    const shut = ui.classList.contains('shut'), wide = innerWidth > 700, v = new THREE.Vector3();
    const left = wide && !shut ? 370 : 16, top = !wide && !shut ? 0.42 * innerHeight + 106 : 56, side = wide ? 40 : 16;
    const inside = () => points.every((p) => {
      v.set(p[0], p[1], p[2]).project(camera);
      const sx = (v.x + 1) / 2 * innerWidth, sy = (1 - v.y) / 2 * innerHeight;
      return v.z < 1 && sx > left && sx < innerWidth - side && sy > top && sy < innerHeight - 30;
    });
    for (let i = 0; i < 60; i++) {
      camera.lookAt(controls.target); camera.updateMatrixWorld();
      if (inside()) break;
      camera.position.sub(controls.target).multiplyScalar(1.04).add(controls.target);
    }
    controls.update();
  }

  /** Goes to a scene: under the cover until everything it needs is loaded and compiled and its first
   *  pictures are drawn. Its clock stands still until then, so nothing is missed. */
  let goal = '', trip = 0, pause: 'no' | 'pictures' | 'all' = 'all', pictures = 0;
  async function go(key: string) {
    const wait = (ms: number) => new Promise((r) => setTimeout(r, ms)), id = ++trip, gone = () => id !== trip;
    goal = key;
    await veil.cover(key);
    if (gone()) return;
    pause = 'all';
    scnSel.value = key;
    build();
    const ready = () => (scenario === 'bungee' ? bungeeFailed || !!bungee?.ready : gpuReady && (!!shop || shopFailed) && (scenario !== 'wall' || wall.ready));
    for (const until = performance.now() + 30e3; !ready() && performance.now() < until;) { await wait(15); if (gone()) return; }
    if (scenario !== 'bungee') await renderer.compileAsync(scene, camera).catch(() => { /* then the first picture does it */ });
    if (gone()) return;
    if (scenario !== 'bungee' && scenario !== 'wall') { await pickComputer(); if (gone()) return; }
    if (scenario !== 'bungee' && scenario !== 'wall') for (const r of ropes) if (r.chain instanceof GpuChain) r.chain.prepare();
    pause = 'pictures'; pictures = 0;
    while (pictures < 3) { await wait(10); if (gone()) return; }
    pause = 'no';
    veil.lift();
  }
  // The faster computer for this many ropes, unless the visitor has picked one. The drop always goes to the
  // graphics card: in real time its four ropes need four steps a picture, too much for the page's thread.
  let picked = false;
  const onCpu = new Map<number, boolean>();
  async function pickComputer() {
    if (!gpuCtx || picked || scenario === 'classic') return;
    const n = ropes.length;
    if (scenario !== 'drop' && !onCpu.has(n)) onCpu.set(n, await processorIsFaster(gpuCtx, ropes.map((r) => r.mat), ropes[0].chain.n).catch(() => false));
    const gpu = scenario === 'drop' || !onCpu.get(n);
    if (gpu !== gpuIn.checked && !picked) { gpuIn.checked = gpu; build(); }
  }
  function build() { rebuild(); showLabels(); frameView(); if (fitNext) { fitView(fitNext); fitNext = null; } }
  let fitNext: number[][] | null = null, endTaken = false;
  const tied = new Set<number>();   // nodes of the pole scene's coil held on the ground
  /** The coil comes loose when the rope is first taken. (Freed bit by bit, the part still held
   *  jerked the rope: 1.7 kN in nylon and 10 kN in steel from a hand that pulls 0.6 kN.) */
  function untie() {
    if (!tied.size || ropes[0].chain.held < 0) return;
    for (const i of tied) ropes[0].chain.pin(i, false);
    tied.clear();
  }
  function rebuild() {
    for (const r of ropes) if (r.chain instanceof GpuChain) r.chain.destroy();
    for (const p of pool) { for (const m of p.meshes.values()) m.mesh.visible = false; p.weight.visible = false; p.fray.group.visible = false; }
    closeup.show(false); near = 0; slowBy = 1; broke = null; brokeFor = 0; known.clear(); tied.clear();
    scenario = scnSel.value as Scenario;
    showBungee(scenario === 'bungee');
    wall.leave(); wallUi.style.display = 'none';
    if (scenario === 'wall') { showWall(); return; }
    if (scenario === 'bungee') { ropes = []; heldRope = null; grabMark.visible = false; return; }
    setWeightRange();
    matSel.style.display = MULTI(scenario) && scenario !== 'classic' && scenario !== 'cut' ? 'none' : '';
    BAR.r = Number(barSel.value) / 2;
    bar.scale.set(BAR.r / 0.03, 1, BAR.r / 0.03);
    const barMoved = BAR.y !== Number(barHSel.value);
    BAR.y = Number(barHSel.value); ANCHOR[1] = BAR.y - 0.4;
    bar.position.y = BAR.y;
    barSel.style.display = barHSel.style.display = scenario === 'bar' ? '' : 'none';
    fallSel.style.display = paceSel.style.display = redropBtn.style.display = DROPS(scenario) ? '' : 'none';
    slowIn.disabled = realTime();
    slowIn.parentElement!.style.opacity = realTime() ? '0.45' : '';
    fillCuts();
    cutSel.style.display = scenario === 'cut' && cutSel.options.length ? '' : 'none';
    kgNow = 0;
    dropIn = -1;

    if (scenario === 'compare') {
      ropes = COMPARE.map(([key, name], j) => {
        const mat = ALL.find((m) => m.key === key)!;
        const x0 = (j - (COMPARE.length - 1) / 2) * COMPARE_DX;
        const pts = Array.from({ length: COMPARE_N }, (_, i) => [x0, BEAM_Y - i * LENGTH / (COMPARE_N - 1), 0]);
        return makeRope(mat, pts, j, name, LENGTH, COMPARE_N - 1, (c) => c.pin(0));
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
      ropes = ['intact', 'cut'].map((name, j) => {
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
      ropes = [[base, 'classic'], [`${base}_learned`, 'learned']].map(([key, name], j) =>
        makeDropRope(ALL.find((m) => m.key === key)!, (j - 0.5) * CLASSIC_DX, j, name));
      dropIn = DROP_HOLD;
    } else {
      const mat = ALL.find((m) => m.key === matSel.value)!;
      const len = (isCord() && CORD_LENGTH[scenario]) || (scenario === 'bar' ? BAR_LENGTH : scenario === 'pole' ? POLE_LENGTH : LENGTH);
      const dl = len / (N - 1), rr = mat.diameter / 2;
      const overBar = polyline([[ANCHOR[0] + 0.045, ANCHOR[1]], [BAR.x - 0.01, BAR.y + BAR.r + rr],
        [BAR.x + 0.02, BAR.y + BAR.r + rr], [BAR.x + BAR.r + rr + 0.003, BAR.y], [BAR.x + BAR.r + rr + 0.003, -10]]);
      const pts: number[][] = [], coil = scenario === 'pole' ? polyline(poleCoil()) : null;
      for (let i = 0; i < N; i++) {
        const t = i * dl;
        if (scenario === 'bar') pts.push(overBar(t));
        else if (coil) { const [x, z] = coil(t); pts.push([x, rr + 0.002, z]); }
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
        if (scenario === 'pole') {
          c.addBar(POLE); c.pin(0);
          for (let i = 1; i < N; i++) if (i * dl > COIL_X - POLE_STAKE[0]) { c.pin(i); tied.add(i); }
        }
      })];
    }

    if (ropes.length > 1 && ropes.every((r) => r.chain instanceof GpuChain)) GpuChain.join(ropes.map((r) => r.chain as GpuChain));

    // camera: framed for the scene when the scene changes (a reset keeps the user's view)
    const view = (s: Scenario) => (s === 'wall' ? 6 : s === 'tow' ? 3 : s === 'free' ? 4 : s === 'pole' ? 2 : s === 'bar' ? 5 : MULTI(s) ? 1 : 0);
    if ((scenario !== lastScenario && view(scenario) !== view(lastScenario)) || (scenario === 'bar' && barMoved)) {
      const [p, t] = [[[2.2, 2.0, 5.6], [0, 1.72, 0]], [[1.4, 2.3, 6.4], [0, 1.8, 0]], [[0.55, 1.15, 1.7], [0, 0.3, 0.15]],
        [[-5.5, 3.6, 8.4], [TOW_VIEW_X, 0.3, 0]], [[0.7, 1.35, 2.9], [0, 0.25, 0]], [[3.4, BAR.y / 2 + 0.3, 4.4], [-0.1, BAR.y / 2, 0]]][view(scenario)];
      camera.fov = scenario === 'tow' ? 47 : 40;       // the whole tug in the picture; the room is no deeper
      camera.updateProjectionMatrix();
      camera.position.set(p[0], p[1], p[2]);
      controls.target.set(t[0], t[1], t[2]);
      controls.update();
      fitNext = scenario === 'pole' ? POLE_FRAME : scenario === 'free' ? [[-1.05, 0, 0], [1.05, 0, 0]] : scenario === 'bar' ? [[-0.5, BAR.y + 0.15, 0], [0.5, BAR.y + 0.15, 0], [-1.45, 0, 0], [0.6, 0, 0.3]] : null;
    }
    lastScenario = scenario;

    const onBeam = scenario === 'hang' || (MULTI(scenario) && scenario !== 'tow');
    // the tow scene moves the camera and the sun along with it; back to the start
    sunHome(scenario === 'tow' ? 6 : 3.5);
    if (scenario === 'tow') { camera.position.x += TOW_VIEW_X - controls.target.x; controls.target.x = TOW_VIEW_X; }
    speedSel.style.display = scenario === 'tow' ? '' : 'none';
    bar.visible = scenario === 'bar';
    stand = onBeam ? 'beam' : scenario === 'span' ? 'posts' : scenario === 'bar' || scenario === 'pole' || scenario === 'tow' ? scenario : null;
    tiedAt = onBeam ? ropes.map((r) => r.chain.x[0]) : [];
    needShop();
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

  gpuIn.addEventListener('change', () => { picked = true; });
  matSel.onchange = scnSel.onchange = gpuIn.onchange = barSel.onchange = barHSel.onchange = fallSel.onchange = cutSel.onchange = speedSel.onchange = () => build();
  // the drop and tow scenes start again with the new weight
  kgIn.onchange = () => { if (DROPS(scenario) || scenario === 'tow') build(); };
  ui.querySelector<HTMLButtonElement>('#reset')!.onclick = () => build();
  redropBtn.onclick = () => redrop();
  // the interface's own controls mirror the selects
  ropePicker(matSel, () => scenario === 'classic');
  chips(barSel, 'Bar diameter'); chips(barHSel, 'Bar height'); chips(fallSel, 'Fall height'); chips(paceSel, 'Speed'); chips(speedSel, 'Speed of the tug');
  addEventListener('hashchange', () => { const k = hashKey(); if (k && k !== 'tensile' && k !== goal) void go(k); });
  const foldBtn = ui.querySelector<HTMLButtonElement>('.fold')!;
  foldBtn.onclick = () => { foldBtn.textContent = ui.classList.toggle('shut') ? '+' : '–'; frameView(); };
  const learnedToo = ALL.some((m) => m.key === 'nylon_learned');
  matSel.value = learnedToo ? 'nylon_learned' : 'nylon';
  void go(learnedToo ? hashKey() || 'bungee' : 'hang');

  // the learned laws' tables, piece by piece while the page has time
  const idle = (f: () => void) => ('requestIdleCallback' in window ? requestIdleCallback(f, { timeout: 200 }) : setTimeout(f, 60));
  const warm = () => { if (ALL.some((m) => m.warm?.())) idle(warm); };
  idle(warm);

  // --- mouse: grab the nearest node of any rope within 24 px, drag it on a camera-facing plane
  const ndc = new THREE.Vector2(), ray = new THREE.Raycaster(), plane = new THREE.Plane(), hit = new THREE.Vector3();
  const el = renderer.domElement;
  const toNdc = (e: PointerEvent) => ndc.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
  el.addEventListener('pointerdown', (e) => {
    if (scenario === 'tow' || scenario === 'bungee' || scenario === 'wall') return;   // the vehicle holds the ropes; no hand
    toNdc(e);
    let best = -1, bestD = 24, bestRope: Rope | null = null;
    const v = new THREE.Vector3();
    for (const r of ropes) {
      const c = r.chain;
      for (let i = 0; i < c.n; i++) {
        v.set(c.x[3 * i], c.x[3 * i + 1], c.x[3 * i + 2]).project(camera);
        const d = Math.hypot((v.x - ndc.x) * innerWidth / 2, (v.y - ndc.y) * innerHeight / 2);
        if (d < bestD && (!c.pinned[i] || tied.has(i))) { bestD = d; best = i; bestRope = r; }
        // the free end lies among the coil's turns: it is easier to hit than they are
        if (scenario === 'pole' && i === c.n - 1 && d < 36) { best = i; bestRope = r; }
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
      closeup, renderer, scene, camera, get shop() { return !!shop; },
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

  const V = new THREE.Vector3();
  function picture() {
    controls.update();
    V.copy(camera.position); keepInside(camera.position);
    if (!V.equals(camera.position)) camera.lookAt(controls.target);
    renderer.render(scene, camera);
  }
  let rate = 1, rateT = 0, rateSim = 0;
  let acc = 0, simT = 0, frameSim = 0;   // frameSim: simulated time of this frame
  let stepHook: ((t: number) => void) | null = null;

  function draw() {
    massPlates.write(kgNow);
    for (const r of ropes) {
      const { chain } = r;
      // heat colour of a segment: tension over its local strength, blue (0) to red (1)
      r.mesh.update(chain.x, chain.L0, chain.broken, r.visR, (k, out) => {
        const q = Math.min(chain.tension[k] / (chain.strength[k] * chain.bendFactor[k]), 1);
        out.setHSL((223 - 223 * q) / 360, 0.85, 0.35 + 0.25 * q);
      }, undefined, chain.bars);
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
    if (h?.held === ropes[0].chain.n - 1) endTaken = true;
    // where to take hold, until the free end was taken once
    if (scenario === 'pole' && !h && !endTaken) {
      const c = ropes[0].chain, o = 3 * (c.n - 1);
      grabMark.visible = true; grabMark.position.set(c.x[o], c.x[o + 1] + 0.01, c.x[o + 2]);
    } else if (h && grabMark.visible) grabMark.position.set(h.x[3 * h.held], h.x[3 * h.held + 1], h.x[3 * h.held + 2]);
  }

  // --- readings
  const kN = (v: number) => num(v / 1e3, 2);
  const pc = (q: number, d = 0) => `${num(100 * q, d).replace(/^-(?=[0.]*$)/, '')}%`;
  const maxTension = (c: AnyChain) => {
    let T = 0, k0 = 0;
    for (let k = 0; k < c.n - 1; k++) if (c.tension[k] > T) { T = c.tension[k]; k0 = k; }
    return [T, k0];
  };
  const noteEl = ui.querySelector<HTMLElement>('#note')!;
  let noteNow = '';
  const note = (html: string) => { if (html !== noteNow) { noteNow = html; noteEl.innerHTML = html; } };
  const swatch = (r: Rope) => `<span class="sw sw-${r.mat.key.replace(/_learned$/, '')}"></span>`;
  const grounded = (r: Rope) => r.weightNode >= 0 && r.chain.x[3 * r.weightNode + 1] <= r.chain.nodeR[r.weightNode] + 1e-3;
  /** One rope of several: name, main reading, load bar with the peak, a line below. */
  const ropeRow = (r: Rope, value: string, left: string, right: string) => {
    const c = r.chain, gone = c.brokeAt >= 0;
    return `<div class="rope"><div>${swatch(r)}<span>${r.name}</span><span class="v${gone ? ' bad' : ''}">${value}</span></div>` +
      loadBar(gone ? 0 : maxTension(c)[0] / r.mat.mbl, c.peak / r.mat.mbl) + `<small><span>${left}</span><span>${right}</span></small></div>`;
  };
  const waits = (s: number, what: string) => (s >= 0 ? `${what} in <b>${num(s)} s</b>` : '');

  // classic / learned: this drop and the earlier ones, the rebound, the state of each rope
  function classicStats() {
    const weightN = kgNow * G, key = ropes[0].mat.key;
    note('The classic model is a force curve written by hand and fitted to the same product: its permanent set is a fixed share of the largest stretch, and it has no bending stiffness and no rate effect. ' +
      'The learned model was trained on the fibre simulation: loading history, permanent set, stiffening on reloading and bending stiffness come from there. The extra force of nylon in a first fast loading, and creep, are added by hand. ' +
      'In the first drop the peaks are close, as both are fitted to the same product. The difference shows when the weight is dropped again.' +
      (key === 'steel' ? ' With steel, turn the camera to the side before the drop: classic steel hangs in a narrow loop like a chain, the bending stiffness of the learned one opens the loop.' : '') +
      (key === 'shockcord' ? ' For the shock cord the classic curve has the locking of the cover above 150% stretch added by hand; the learned model is not trained above 140% and lets a heavier weight down to the floor.' : ''));
    return `<div>${waits(dropIn, 'let go') || `<b>drop ${ropes[1].peaks.length + 1}</b>`} <span class="dim">· ${slowNote()}</span></div>` + ropes.map((r) => {
      const c = r.chain, reb = Number.isFinite(r.yUp) ? `rebound ${((r.yUp - r.yLow) * 100).toFixed(0)} cm` : '';
      return ropeRow(r, `${kN(c.peak)} kN`, r.peaks.length ? `before: ${r.peaks.map((p) => num(p / 1e3, 1)).join(', ')}` : `${num(c.peak / weightN)} times the weight`,
        c.brokeAt >= 0 ? '<span class="bad">broke</span>' : grounded(r) ? 'reached the floor' : reb || (dropIn >= 0 ? '' : 'held'));
    }).join('');
  }

  // cut scene: the load on each rope and where it broke, against the expected break loads
  function cutStats() {
    const mat = ropes[0].mat, cut = CUTS[mat.key.replace(/_learned$/, '')]?.[Number(cutSel.value)];
    if (!cut || !mat.cutEff) {
      note('There is no cut test of this rope in the fibre simulation (the cut cases of the shock cord were not generated).');
      return '<p class="say warn">No cut test for the shock cord: both ropes are intact.</p>';
    }
    note(`In the right rope the fibres that carry ${pc(cut.c)} of the load are cut. The expected break is the break load for the intact rope, and that times the strength ratio of the cut section for the cut one ` +
      `(source: ${mat.cutLabel}). In the cut test of the fibre simulation the ratio is ${num(cut.ref, 2)}. The strength of each piece is random, so the break is off by a few percent; the intact rope breaks at its weakest place.` +
      (mat.branch ? '' : ' The classic model uses a simple rule for the cut: the fibres left carry the load at the same strength.') + ' The cut changes the strength of the section, not its stretch.');
    return ropes.map((r) => {
      const c = r.chain, e = r.cutEff ?? 1;
      return ropeRow(r, r.breakN ? `${kN(r.breakN)} kN` : `${kN(maxTension(c)[0])} kN`, `expected break ${kN(e * mat.mbl)} kN` + (r.cutEff ? ` (×${num(e, 2)})` : ''),
        c.brokeAt < 0 ? '' : c.brokeAt === c.cutAt ? '<span class="bad">broke at the cut</span>' : '<span class="bad">broke</span>');
    }).join('');
  }

  // tow scene: the snatch on each rope and how far its block came
  function towStats() {
    note(`Each rope pulls a block of ${kgNow.toFixed(0)} kg; its friction on the floor is 0.6, so dragging it takes ${kN(0.6 * kgNow * G)} kN. The rope is ${TOW_LENGTH.toFixed(0)} m long with ${num(TOW_SLACK)} m of slack; the tug goes ${TOW_RUN} m and stops. ` +
      'When the slack is gone the block is pulled up to the speed of the tug at once. A stretchy rope does it over a long way with a small force, and gives the spare energy back, which flings the block forward; kinetic tow ropes are made of nylon for that reason. ' +
      'The shock cord is not in this scene: it cannot drag these blocks and would stretch past the 140% the model was trained on.');
    return `<div>${waits(towIn, 'sets off') || `tug <b>${num(towV)} m/s</b>`} <span class="dim">· front to back</span></div>` + ropes.map((r) => {
      const c = r.chain, moved = c.x[3 * r.weightNode] - (r.blockX0 ?? 0);
      return ropeRow(r, `${kN(c.peak)} kN`, `block ${num(moved)} m, top ${num(r.blockVmax ?? 0)} m/s`,
        c.brokeAt >= 0 ? '<span class="bad">broke</span>' : moved < 0.05 && towIn < 0 && towX > TOW_X0 + TOW_LENGTH ? 'block did not move' : pc(c.peak / r.mat.mbl));
    }).join('');
  }

  function compareStats() {
    if (scenario === 'classic') return classicStats();
    if (scenario === 'cut') return cutStats();
    if (scenario === 'tow') return towStats();
    const weightN = kgNow * G, drop = scenario === 'drop';
    note((drop
      ? `The weight is let go ${num(Number(fallSel.value), 2)} m above the point where the 1 m rope gets tight (fall factor ${num(Number(fallSel.value) / DROP_LENGTH, 2)}). A stretchy rope takes up the same energy over a long way with a small force; ` +
        'stiff steel has to stop it over a short way, and the force reaches tens of times the weight. The shock cord may let the weight down to the floor: the model is not trained above 140% stretch.'
      : 'At the same weight the stretch and the swing differ because of the material. As the weight rises the ropes break in the order of their break loads.') +
      ' The bar shows the load over the break load; the white line is the largest load so far.');
    return `<div>${drop ? waits(dropIn, 'let go') || `${kN(weightN)} kN of weight dropped` : `<b>${kN(weightN)} kN</b> on each rope`} <span class="dim">· ${drop ? slowNote() : 'left to right'}</span></div>` + ropes.map((r) => {
      const c = r.chain, eps = c.ropeLength() / r.len - 1;
      const end = c.brokeAt >= 0 ? '<span class="bad">broke</span>' : grounded(r) && kgNow > 0.05 ? 'reached the floor' : `stretch ${pc(eps, drop ? 0 : 1)}`;
      return drop ? ropeRow(r, `${kN(c.peak)} kN`, `${num(c.peak / weightN)} times the weight`, end)
        : ropeRow(r, `${kN(c.brokeAt >= 0 ? c.peak : maxTension(c)[0])} kN`, `break load ${kN(r.mat.mbl)} kN`, end);
    }).join('');
  }

  // pole scene: the turn of the rope round the pole, the tension on its stake side and its free
  // side, and the most the friction can hold between them
  function poleStats(c: AnyChain): [string, string][] {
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
    if (k0 < 0) return [['turns', 'the rope is off the pole']];
    // the sides a little off the pole: the corner where the rope leaves it holds friction too
    const Ta = c.tension[Math.max(k0 - 3, 0)], Tb = c.tension[Math.min(k1 + 3, c.n - 2)];
    return [['turns', `${num(phi / (2 * Math.PI), 2)} (${(phi * 180 / Math.PI).toFixed(0)}°)`],
      ['at the stake', `${kN(Ta)} kN`], ['at the free end', `${kN(Tb)} kN`],
      ['ratio of the two', Math.min(Ta, Tb) > 2 ? `<b>${num(Math.max(Ta, Tb) / Math.min(Ta, Tb), 1)}</b>` : '–'],
      ['friction can hold', num(Math.exp(POLE.mu * phi), 1)]];
  }

  function updateStats() {
    kgv.textContent = `${scenario === 'cut' ? kgNow.toFixed(0) : num(sliderKg(), kgMax < 20 ? 1 : 0)} kg`;
    if (MULTI(scenario)) { stats.innerHTML = compareStats(); return; }
    const r = ropes[0], { chain, mat, weightNode } = r;
    const [Tmax] = maxTension(chain), gone = chain.brokeAt >= 0;
    const rows: [string, string][] = [['largest', `${kN(chain.peak)} kN`], ['stretch', gone ? '–' : pc(chain.ropeLength() / r.len - 1, 1)]];
    if (weightNode >= 0 && scenario !== 'bar') rows.push(['hanging weight', `${kN(kgNow * G)} kN${grounded(r) && kgNow > 0.05 ? ', on the floor' : ''}`]);
    let more = '';
    if (scenario === 'bar') {
      // tension on each side of the bar: anchor side (first segment), weight side (last)
      rows.push(['weight side', `${kN(chain.tension[chain.n - 2])} kN${grounded(r) && kgNow > 0.05 ? ', on the floor' : ''}`], ['tied side', `${kN(chain.tension[0])} kN`]);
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
        const Dd = 2 * BAR.r / mat.diameter, e = bendEfficiency(mat.bendEff, Dd, wrap);
        rows.push(['bar / rope diameter', num(Dd)], ['wrap angle', `${(wrap * 180 / Math.PI).toFixed(0)}°`], ['expected break over the bar', `${kN(e * mat.mbl)} kN (×${num(e, 2)})`]);
      }
    }
    if (scenario === 'pole') rows.push(...poleStats(chain));
    if (chain.held >= 0) {
      const F = chain.handForce();
      rows.push(['pull of the hand', `${kN(F)} kN`]);
      if (F >= 0.98 * chain.handMaxForce) more += '<p class="say">The rope slips through the hand: a person pulls no harder than this.</p>';
    }
    if (gone) more += `<p class="say bad">The rope broke ${pc((chain.brokeAt + 0.5) / (chain.n - 1))} of its length from the ${scenario === 'hang' ? 'top' : 'tied'} end.${scenario === 'bar' ? ' The expected break is the mean of many ropes; each single one is a little stronger or weaker.' : ''}</p>`;
    if (mat.branch && mat.trainedStrain) {
      // learned law: say when a segment has gone past the strains seen in training
      let emax = 0;
      for (let k = 0; k < chain.n - 1; k++) if (!chain.broken[k] && chain.epsMax[k] > emax) emax = chain.epsMax[k];
      if (emax > mat.trainedStrain) more += `<p class="say warn">Outside the training range: stretch ${pc(emax, 1)}, at most ${pc(mat.trainedStrain, 1)} in training. The result is a guess.</p>`;
    }
    stats.innerHTML = `<div class="big"><b>${kN(Tmax)}</b><span>kN</span><span class="r${gone ? ' bad' : ''}">${gone ? 'Broke' : pc(Tmax / mat.mbl)}</span></div>` +
      loadBar(gone ? 0 : Tmax / mat.mbl, chain.peak / mat.mbl) + kv([['break load', `${kN(mat.mbl)} kN`], ...rows]) + more;
    note('Take the rope with the mouse and drag it; dragging beside it turns the camera. The hand is as strong as a person: it pulls up to 0.6 kN, then the rope slips. ' + (mat.branch
      ? `The material is a network trained on the fibre simulation: stretch, loading history, permanent set and bending stiffness. Computed on the ${chain instanceof GpuChain ? 'GPU' : 'CPU'}.`
      : 'Classic model: a material curve fitted to the real product by hand.') +
      ' Bent over a bar, the rope loses as much strength as in the pin tests of the fibre simulation.' + (mat.branch && mat.caveat ? ` Note: ${mat.caveat}` : ''));
  }

  return {
    render(dt: number) {
      if (pause === 'all') return;
      if (pause === 'pictures') { dt = 0; pictures++; }
      if (scenario === 'bungee') {
        if (bungee) bungee.render(dt); else renderer.render(empty, camera);
        return;
      }
      if (scenario === 'wall') { wall.render(dt); picture(); return; }
      // weights ramp to the slider value over ~1 s, so adding one is not a sudden drop
      const target = ropes[0].weightNode >= 0 ? sliderKg() : 0;
      pick(dt);
      untie();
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
        kgNow += Math.sign(target - kgNow) * Math.min(Math.abs(target - kgNow), Math.max(kgMax / 500, target, kgNow) * ds * 0.5);
        for (const r of ropes) if (r.weightNode >= 0) r.chain.hang(r.weightNode, kgNow);
      }
      acc = Math.min(acc + dt, 0.1);
      const h = 1 / 60;
      // simulated time per frame, in steps no longer than the drops need: a faster picture has more of them,
      // so the peaks and the breaks stay the same
      const own = DROPS(scenario) ? h / DROP_SLOW : h, each = Math.max(1, Math.ceil(pace() / slowBy - 1e-9)), hs = own * pace() / slowBy / each;
      const t0 = simT;
      // each rope keeps out of the other ropes' boxes (where they are at the frame start). Only for ropes
      // stepped alone: together they push each other's boxes (ropeContacts.ts, GpuChain.join)
      if (ropes.length > 1) for (const r of ropes) {
        const ob: number[] = [];
        for (const o of ropes) {
          if (o === r || o.weightNode < 0 || kgNow <= 0.05) continue;
          const x = o.chain.x, i = o.weightNode;
          ob.push(x[3 * i], x[3 * i + 1] - o.chain.boxDrop(i), x[3 * i + 2], o.chain.nodeR[i]);
        }
        r.chain.obstacles = ob;
      }
      // (a card that cannot keep up gets no longer queue: the ropes move slower, the picture stays smooth)
      const lead = ropes[0].chain;
      while (acc >= h) {
        if (lead instanceof GpuChain && lead.waiting >= Math.max(4, 2 * each)) { acc = Math.min(acc, h); break; }
        for (let i = 0; i < each; i++) {
          stepHook?.(simT); moveHand(hs);
          if (scenario === 'tow') driveVehicle(hs);
          const c0 = performance.now();
          // ropes that can touch go through their steps together
          if (ropes.length > 1 && ropes.every((r) => r.chain instanceof Chain)) stepTogether(ropes.map((r) => r.chain as Chain), hs);
          else for (const r of ropes) r.chain.step(hs);
          const gpus = ropes.filter((r) => r.chain instanceof GpuChain).length;
          perf.steps += ropes[0].chain instanceof GpuChain ? ropes[0].chain.cpu.substeps : ropes[0].chain.substeps;
          perf.where = gpus === 0 ? 'CPU' : gpus === ropes.length ? 'GPU' : 'GPU + CPU';
          if (gpus === 0) { perf.ms += performance.now() - c0; perf.timed++; }      // the GPU's own time is not seen from here
          simT += hs;
        }
        acc -= h;
      }
      if (scenario === 'tow') {
        shop?.tug(towX);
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
      // how fast the ropes really move, in real time
      if (!realTime() || dropIn >= 0) { rateT = 0; rateSim = 0; rate = 1; }
      else { rateT += dt; rateSim += frameSim; if (rateT > 1) { rate = rateSim / rateT; rateT = rateSim = 0; } }
      draw();
      if (performance.now() > nextStats) { nextStats = performance.now() + 90; updateStats(); }
      picture();
      drawCloseup(dt);
    },
    resize() { camera.aspect = innerWidth / innerHeight; frameView(); bungee?.resize(); },
  };
}
