// The bungee jump: a person leaps from a bridge on a bundle of learned shock cords. One cord of the
// bundle is simulated with its share of the weight (demo/rope/bungeeShape.ts); the canyon, bridge
// and jumper come from Blender (art/bungee/). A scene of its own: real distances, daylight, its own
// cameras and panel.
//
// The physics (demo/rope/bungeeSim.ts, the CPU chain) runs ahead in a worker and is shown between its
// steps (frames.ts): the camera travels with the jumper at up to 20 m/s, where any unevenness of
// the simulated motion against the camera's shows as judder.
import * as THREE from 'three/webgpu';
import { Closeup, Fray } from '../closeup';
import { perf } from '../perf';
import { chips, kv, loadBar, num, syncChips } from '../ui';
import { G } from '../rope/chain';
import type { RopeMaterial } from '../rope/materials';
import { LOOKS, RopeMesh, lookOf } from '../rope/ropeMesh';
import { BUNGEE, cordsFor, bundleRadius } from '../rope/bungeeShape';
import { SUN, loadValley } from './valley';
import { Jumper } from './jumper';
import { Jump } from './frames';
import { Splash } from './splash';
import type { FromWorker, ToWorker } from './worker';

type View = 'film' | 'deck' | 'tele' | 'wide' | 'eyes' | 'selfie';
const VIEWS: [View, string][] = [['film', 'Follow'], ['deck', 'Bridge'], ['tele', 'Tele'], ['wide', 'Wide'], ['eyes', 'Helmet'], ['selfie', 'Selfie']];
// the long lens: over the canyon, higher than the bridge, ahead of the leap and to one side
const TELE = new THREE.Vector3(33, 61, 37);
// from the bridge down to the jumper, the whole cord in the picture
const WIDE = new THREE.Vector3(34, 34, 22);
const KG: [number, number] = [45, 200];
// Bundles to choose from. What one cord carries in this leap was measured (tools/bungee_scene.ts):
// every bundle held up to HOLDS kg per cord and broke from BREAKS kg on.
const BUNDLES = [100, 75, 50, 40, 30, 25, 20, 15, 10];
const HOLDS = 9, BREAKS = 10;
const cordsToBreak = (kg: number) => Math.floor(kg / 10.5);
// The same leap on other ropes (tools/bungee_scene.ts, BS_ROPE): kg per rope that each held, and broke at.
const ROPES: Record<string, { name: string; holds: number; breaks: number }> = {
  shockcord: { name: 'Shock cord', holds: HOLDS, breaks: BREAKS },
  nylon: { name: 'Nylon', holds: 90, breaks: 105 }, polyester: { name: 'Polyester', holds: 50, breaks: 65 }, steel: { name: 'Steel', holds: 50, breaks: 65 },
};
const STIFF_COUNTS = [1, 2, 4];
// The most a fall-arrest body harness may put on a person: OSHA 29 CFR 1926.502(d)(16)(ii), 1,800 lbf
const LIMIT = 8000;                // N
const EXPOSURE = 0.62;

// slow motion round a break: 1 / speed, and s of the jump before and after it
const SLOW = 16, BEFORE = 0.07, AFTER = 0.11;

const BODY_NOTE = 'The body is 14 jointed parts; how strong the muscles are and what they try to do is an estimate. "Hang still" runs the jump unseen and brakes the bounces, which would take about a minute to die out. This is a demonstration, not a safety calculation.';

export interface Bungee { readonly ready: boolean; enter(): void; leave(): void; render(dt: number): void; resize(): void }

const ease = (x: number) => { const t = Math.min(Math.max(x, 0), 1); return t * t * (3 - 2 * t); };

export async function createBungee(renderer: THREE.WebGPURenderer, ui: HTMLElement, mats: RopeMaterial[]): Promise<Bungee> {
  const [valley, jumper] = await Promise.all([loadValley(), Jumper.load()]);
  const scene = new THREE.Scene();
  scene.add(valley.group, jumper.group);
  scene.background = valley.sky;
  scene.backgroundIntensity = 1 / valley.scale;
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromEquirectangular(valley.env).texture;
  scene.environmentIntensity = 1 / valley.scale;
  pmrem.dispose();
  // the sun, with one shadow map over the bridge and the platform (the canyon's shadows are baked)
  const sun = new THREE.DirectionalLight(SUN.color, SUN.intensity);
  sun.position.copy(valley.sunDir).multiplyScalar(110).add(new THREE.Vector3(-3, 38, 0));
  sun.target.position.set(-3, 38, 0);
  sun.castShadow = true;
  sun.shadow.mapSize.set(4096, 4096);
  Object.assign(sun.shadow.camera, { left: -56, right: 56, top: 26, bottom: -30, near: 20, far: 200 });
  sun.shadow.bias = -0.0006; sun.shadow.normalBias = 0.03;
  scene.add(sun, sun.target);

  const camera = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, 0.05, 12000);

  // the bundle
  const L0 = new Float64Array(BUNGEE.nodes - 1).fill(BUNGEE.length / (BUNGEE.nodes - 1));
  const cord = new RopeMesh(BUNGEE.nodes - 1, 4, 16);
  scene.add(cord.mesh);
  cord.mesh.receiveShadow = false;
  const fray = new Fray(), closeup = new Closeup();
  scene.add(fray.group);
  const splash = new Splash();
  scene.add(splash.group);

  ui.innerHTML = `
    <span class="dim">Camera</span><select id="bv"></select>
    <div class="slide"><div><span class="dim">Jumper</span><b id="bkv"></b></div><input id="bk" type="range" min="${KG[0]}" max="${KG[1]}" value="75" aria-label="The jumper's weight"></div>
    <div class="chips ropes" role="group" aria-label="Rope">${Object.entries(ROPES).map(([k, r]) => `<button type="button" data-v="${k}"><span class="sw sw-${k}"></span>${r.name}</button>`).join('')}</div>
    <span class="dim" id="bbl"></span><select id="bb" style="width:100%;margin:4px 0 6px" aria-label="Bundle of cords"></select>
    <div id="bw" style="line-height:1.35"></div>
    <div class="act"><button id="bj" class="go" type="button">Jump</button><button id="bh" type="button" title="the end of the jump: the bounces have died out and the jumper hangs still">Hang still</button></div>
    <div id="bst"></div>
    <div id="btr"></div>
    <canvas id="bc" width="640" height="300" style="margin-top:10px"></canvas>
    <details><summary>View</summary><div class="sw-list">
      <label title="plays at a quarter of the speed"><input id="bs" type="checkbox"> Slow motion ×4</label>
      <label title="at the top right: the cord's point nearest to breaking"><input id="bz" type="checkbox" checked> Close-up</label>
      <label title="time runs 16 times slower round a break, with finer steps of the physics"><input id="bx" type="checkbox" checked> Slow motion at a break</label></div></details>
    <details><summary>How is it computed?</summary><p id="bn"></p></details>`;
  const $ = <T extends HTMLElement>(id: string) => ui.querySelector<T>('#' + id)!;
  const viewSel = $<HTMLSelectElement>('bv'), kgIn = $<HTMLInputElement>('bk'), slowIn = $<HTMLInputElement>('bs'), closeIn = $<HTMLInputElement>('bz'), breakIn = $<HTMLInputElement>('bx'), bunSel = $<HTMLSelectElement>('bb');
  let rope = 'shockcord', mat = mats[0];
  const isCord = () => rope === 'shockcord';
  function pickRope(k: string) {
    rope = k; mat = mats.find((m) => m.key === `${k}_learned`)!;
    bunSel.replaceChildren(...(isCord() ? ['auto', 'break', ...BUNDLES] : STIFF_COUNTS).map((v) => new Option('', String(v))));
    $('bbl').textContent = isCord() ? 'Bundle of cords' : 'Ropes side by side';
    for (const b of pickers) b.setAttribute('aria-pressed', String(b.dataset.v === k));
    $('bn').innerHTML = isCord()
      ? `The bundle: 8 mm shock cords side by side, ${BUNGEE.length} m long. Parallel cords share the load evenly; one is computed with its share of the weight ` +
        'and the learned model, and the force is multiplied by their number. The loss on later bounces comes from the fibre simulation, air drag is an estimate. ' +
        'Stretch beyond 142% is not learned: to 187% the load follows the fibre simulation, then a straight line to the maker\'s break load (1.11 kN). ' + BODY_NOTE
      : `The same leap on ${BUNGEE.length} m of ${mat.label}, with the learned model the other scenes use. The fall is the same as on the bungee, but this rope has to stop it over ` +
        `${k === 'nylon' ? 'a few metres' : k === 'polyester' ? 'little more than a metre' : 'some centimetres'} instead of about 18 m, so the force is many times larger. Its catch is computed in much finer steps. ` +
        'The model knows nothing about injuries, so none are shown: the panel compares the pull with the limit for a harness instead. ' + BODY_NOTE;
  }
  const pickers = Array.from(ui.querySelectorAll<HTMLButtonElement>('.ropes button'));
  for (const b of pickers) b.onclick = () => { if (b.dataset.v === rope) return; pickRope(b.dataset.v!); restart(); };
  pickRope(rope);
  for (const [k, l] of VIEWS) viewSel.add(new Option(l, k));
  chips(viewSel, 'Camera', 'wrap');
  const plot = $<HTMLCanvasElement>('bc').getContext('2d')!;

  const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
  const send = (m: ToWorker) => worker.postMessage(m);
  let jump = new Jump(0, BUNGEE.nodes), stick = false, kg = 75, cords = 50, visR = 0.03, failed = false, sent = 0;
  worker.onmessage = (ev: MessageEvent<FromWorker>) => {
    const m = ev.data;
    if (m.type === 'failed') failed = true;
    const j = m.type === 'frames' ? (m.id === jump.id ? jump : m.id === rest?.id ? rest : null) : null;
    if (j && m.type === 'frames') { j.add(m.first, m.count, m.data); substeps = m.substeps; cost += ((m.ms / m.count) - cost) * (cost ? 0.1 : 1); }
  };
  worker.onerror = () => { failed = true; };
  let substeps = 0, cost = 0;      // the worker's: solver steps per frame, ms per frame (running mean)
  let t = 0;                       // s since the push-off started (the wait before it is negative)
  let low = Infinity, peakF = 0, vMax = 0, tFree = 0, seed = 1, active = false, begun = false;
  let hist: number[] = [];         // t, height of the head, load (g) at 20 Hz
  const ring = new THREE.Vector3(), prev = new THREE.Vector3(), vel = new THREE.Vector3();
  const look = new THREE.Vector3(), focus = new THREE.Vector3();
  let gMax = 0;                    // largest load (g) since the last point of the plot
  // the ropes tried with this jumper: the largest pull of each
  let tried = new Map<string, { rope: string; n: number; peak: number; broke: boolean }>();
  let force = 0, moved = 0, slowBy = 1, cut = true;       // cut: the camera jumps to its view in the next frame

  const chosen = (w: number) => (bunSel.value === 'auto' ? cordsFor(w) : bunSel.value === 'break' ? cordsToBreak(w) : Number(bunSel.value));
  // the jumper hanging still: made in the background while the old jump goes on, then shown in its place
  let rest: Jump | null = null, resting = false, lastId = 0;
  function hangStill() {
    rest = new Jump(++lastId, BUNGEE.nodes);
    send({ type: 'jump', id: rest.id, rope, kg, cords, seed: seed++, stick, rest: true });
    describe();
  }
  function showRest() {
    jump = rest!; rest = null; resting = true; sent = 0;
    viewSel.value = 'wide'; viewSel.onchange!(new Event('change')); syncChips();
    describe();
    begin();
  }
  function restart() {
    rest = null; resting = false;
    if (kg !== Number(kgIn.value)) tried = new Map();
    kg = Number(kgIn.value); cords = chosen(kg);
    // (the catch of a stiff rope takes longer to compute than to watch: a longer start)
    jump = new Jump(++lastId, BUNGEE.nodes, isCord() ? undefined : 120);
    stick = viewSel.value === 'selfie';
    jumper.holdStick(stick, stick);
    send({ type: 'jump', id: jump.id, rope, kg, cords, seed: seed++, stick, rest: false });
    describe();
    begun = false; sent = 0;
    // (a single rope is drawn thicker than it is, to be seen from the cameras)
    visR = isCord() ? bundleRadius(cords) : Math.max(bundleRadius(cords, mat.diameter), 0.014);
    const skin = isCord() ? LOOKS.bundle : lookOf(rope);
    cord.setLook(skin, isCord() ? 1 : visR / (mat.diameter / 2));
    fray.setLook(skin);
    closeup.show(false);
    cord.mesh.castShadow = true;
    jumper.setWeight(kg);
  }

  /** The new jump's first picture, once the worker has made it. */
  function begin() {
    begun = true;
    low = Infinity; peakF = vMax = tFree = gMax = 0; hist = [];
    jumper.load = 0;
    jump.advance(0);
    readJump();
    jumper.update(ring, jump.body, 0, t, 0);
    prev.copy(jumper.com); vel.set(0, 0, 0);
    focus.copy(jumper.com);
    cut = true;
  }

  function readJump() {
    const e = jump.n - 1, x = jump.x, o = 3 * e;
    ring.set(x[o], x[o + 1], x[o + 2]);
    force = jump.force; t = jump.t;
  }

  /** Shows the jump `s` seconds further on. */
  function play(s: number) {
    const at = jump.at, h = jump.advance(s);
    perf.steps += (jump.at - at) * substeps; perf.where = 'CPU'; perf.ms += cost; perf.timed++;
    moved = h;
    if (jump.at - sent > 20) { sent = jump.at; send({ type: 'played', id: jump.id, frame: Math.floor(sent) }); }
    if (h <= 0) return;
    readJump();
    jumper.update(ring, jump.body, force / (kg * G), t, h);
    vel.copy(jumper.com).sub(prev).divideScalar(h); prev.copy(jumper.com);
    if (t > BUNGEE.push) {
      low = Math.min(low, jumper.head.y);
      peakF = jump.peak; vMax = Math.max(vMax, vel.length());
      // (the cord's first tug, right after the leap, is not the catch)
      if (tFree === 0 && t > BUNGEE.push + 0.6 && force > 0.25 * kg * G) tFree = t;
    }
    gMax = Math.max(gMax, jump.held ? 1 : force / (kg * G));
    if (t < 40 && (hist.length === 0 || t - hist[hist.length - 3] >= 0.05)) { hist.push(t, jumper.head.y, gMax); gMax = 0; }
  }

  /** What the chosen weight and bundle will do, before the jump. */
  function describe() {
    const w = Number(kgIn.value), n = chosen(w);
    const { holds, breaks, name } = ROPES[rope], things = (c: number) => (isCord() ? `${c} cords` : `${c} rope${c > 1 ? 's' : ''}`);
    const fate = (c: number) => (w / c <= holds ? 'holds' : w / c >= breaks ? 'BREAKS' : 'borderline');
    $('bkv').textContent = `${w} kg`;
    for (const o of Array.from(bunSel.options)) {
      o.textContent = o.value === 'auto' ? `safe: ${cordsFor(w)} cords` : o.value === 'break' ? `thin enough to break: ${cordsToBreak(w)} cords` : `${things(Number(o.value))}: ${fate(Number(o.value))}`;
    }
    const f = fate(n), most = Math.floor(holds * n / 5) * 5, one = !isCord() && n === 1, s = one ? 's' : '', it = one ? 'it' : 'they';
    const these = isCord() ? `${n} cords` : `${one ? 'One' : n} ${name.toLowerCase()} rope${one ? '' : 's'}`;
    $('bw').innerHTML = `<span class="${f === 'holds' ? (isCord() && w / n > 1.6 ? 'warn' : 'dim') : 'bad'}">` + (f === 'BREAKS'
      ? `${these} hold${s} a jumper of up to ${most} kg: at ${w} kg ${it} <b>break${s}</b>.`
      : f === 'borderline' ? `${w} kg is <b>borderline</b> for ${these.toLowerCase()}: ${it} may break or hold.`
      : isCord() ? `${these} <b>hold</b> up to about ${most} kg in this jump, so ${w} kg is fine.`
      : `${these} hold${s} ${w} kg in this jump. What ${it} do${one ? 'es' : ''} to the jumper is shown below.`) + '</span>';
    const hb = $<HTMLButtonElement>('bh');
    hb.disabled = f === 'BREAKS' || rest !== null; hb.textContent = rest ? 'Settling…' : 'Hang still';
  }

  // --- cameras
  const eyeP = new THREE.Vector3(), tgt = new THREE.Vector3(), A = new THREE.Vector3(), B = new THREE.Vector3(), m4 = new THREE.Matrix4();
  // Smooth following, exact for a target that moves evenly during the frame. The usual
  // x += (target - x) (1 - exp(-dt / tau)) trails by an amount that depends on dt: at 18 m/s the
  // film camera shifted 15 cm against the jumper whenever a frame took 33 ms instead of 16.
  const lastEye = new THREE.Vector3(), lastLook = new THREE.Vector3(), lag = new THREE.Vector3();
  function follow(x: THREE.Vector3, last: THREE.Vector3, target: THREE.Vector3, dt: number, tau: number) {
    if (cut || dt <= 0) { if (cut) x.copy(target); last.copy(target); return; }
    lag.copy(target).sub(last).multiplyScalar(tau / dt);                    // the steady trail
    x.sub(last).add(lag).multiplyScalar(Math.exp(-dt / tau)).add(target).sub(lag);
    last.copy(target);
  }
  const onBody = new THREE.Quaternion();                                   // the selfie camera's turn from the breast
  function moveCamera(dt: number) {
    const view = viewSel.value as View;
    let fov = 40;
    camera.up.set(0, 1, 0);
    if (view === 'eyes') {
      const { pos, dir, up } = jumper.eye;
      // an action camera on the helmet: wide, and tilted to where the jumper looks: down past the
      // platform's edge while standing, along the outstretched arms (to the water) in the air
      fov = 96;
      camera.position.copy(pos);
      tgt.copy(dir).addScaledVector(up, -0.35 + 0.38 * ease((t - 0.1) / 0.8) + 0.6 * Math.min(jumper.load, 1.6)).normalize();
      const q = new THREE.Quaternion().setFromRotationMatrix(m4.lookAt(A.set(0, 0, 0), tgt, up));
      if (cut) camera.quaternion.copy(q); else camera.quaternion.slerp(q, 1 - Math.exp(-dt / 0.06));
    } else if (view === 'deck') {
      fov = 52;
      camera.position.set(-0.75, 51.72, 1.12);
      look.copy(jumper.com);
      follow(focus, lastLook, look, dt, 0.10);
      camera.lookAt(focus);
    } else if (view === 'tele') {
      // a long lens on a tripod: it only turns and zooms, wider in the fall to show the cord
      const s = ease((t - 0.2) / 1.6);
      camera.position.copy(TELE);
      look.copy(jumper.com); look.y += 0.2 + 0.9 * s;
      follow(focus, lastLook, look, dt, 0.10);
      camera.lookAt(focus);
      fov = (2 * Math.atan((2.0 + 1.7 * s) / TELE.distanceTo(focus)) * 180) / Math.PI;
    } else if (view === 'wide') {
      // the whole way from the bridge to the jumper, never closer than 14 m of it
      camera.position.copy(WIDE);
      const lo = Math.min(jumper.com.y - 2.5, 38), hi = 52;
      look.set(1.5, (lo + hi) / 2, 0); look.x += 0.35 * (jumper.com.x - 1.5);
      follow(focus, lastLook, look, dt, 0.25);
      camera.lookAt(focus);
      const half = (hi - focus.y) * 1.08;
      fov = (2 * Math.atan(half / WIDE.distanceTo(focus)) * 180) / Math.PI;
    } else if (view === 'selfie') {
      // on the stick in the jumper's hand: the body stays upright in the picture, the world turns
      fov = 74;
      const { pos, at, up, body } = jumper.selfie;
      camera.position.copy(pos).addScaledVector(up, 0.06);
      camera.position.y = Math.max(camera.position.y, 0.2);
      // steadied against the body, not the world: the jumper stays in the picture through the catch
      const q = new THREE.Quaternion().copy(body).invert().multiply(new THREE.Quaternion().setFromRotationMatrix(m4.lookAt(camera.position, at, up)));
      if (cut) onBody.copy(q); else onBody.slerp(q, 1 - Math.exp(-dt / 0.06));
      camera.quaternion.copy(body).multiply(onBody);
    } else {
      // film: close on the platform, then out over the canyon and down with the jumper
      const s = ease((t - 0.15) / 1.5);
      A.set(4.1, 51.35, 3.5); B.set(13.5, Math.max(5, jumper.com.y * 0.84 + 8.5), 10.5);
      eyeP.copy(A).lerp(B, s);
      follow(camera.position, lastEye, eyeP, dt, 0.22);
      // look a little ahead of the fall and keep the cord in the picture
      look.copy(jumper.com); look.y += 0.4 + 2.2 * s;
      follow(focus, lastLook, look, dt, 0.09);
      camera.lookAt(focus);
      fov = 34 + 8 * s;
    }
    cut = false;
    // the panel covers the left of the screen: shift the picture a little to the right
    const shift = view === 'eyes' ? 0 : Math.min(150, innerWidth * 0.1);
    camera.setViewOffset(innerWidth, innerHeight, -shift, 0, innerWidth, innerHeight);
    if (camera.fov !== fov) { camera.fov = fov; camera.updateProjectionMatrix(); }
  }
  viewSel.onchange = () => { cut = true; jumper.helmetCam(viewSel.value === 'eyes');
    // the stick is in the hand from the start of a jump or not at all
    if (viewSel.value === 'selfie' && !stick) restart(); else jumper.holdStick(stick, viewSel.value === 'selfie');
  };
  // (the slider alone clears nothing: a new weight starts a new jump, and a new list)
  kgIn.oninput = () => { describe(); jumper.setWeight(Number(kgIn.value)); };
  bunSel.onchange = () => { describe(); restart(); };
  kgIn.onchange = () => restart();
  $<HTMLButtonElement>('bj').onclick = () => { if (resting && viewSel.value === 'wide') { viewSel.value = 'film'; syncChips(); } restart(); };
  $<HTMLButtonElement>('bh').onclick = () => hangStill();

  // --- panel
  function strip(y0: number, h: number, k: number, lo: number, hi: number, color: string, label: string, now: string, ref?: number) {
    const W = plot.canvas.width, T = 40, X = (v: number) => 8 + (v / T) * (W - 16), Y = (v: number) => y0 + h - ((v - lo) / (hi - lo)) * h;
    plot.strokeStyle = '#ffffff22'; plot.lineWidth = 1;
    plot.beginPath(); plot.moveTo(8, Y(lo)); plot.lineTo(W - 8, Y(lo)); plot.stroke();
    if (ref !== undefined) { plot.setLineDash([6, 6]); plot.beginPath(); plot.moveTo(8, Y(ref)); plot.lineTo(W - 8, Y(ref)); plot.stroke(); plot.setLineDash([]); }
    plot.strokeStyle = color; plot.lineWidth = 3; plot.lineJoin = 'round';
    plot.beginPath();
    for (let i = 0; i < hist.length; i += 3) {
      const px = X(Math.max(hist[i], 0)), py = Y(Math.min(Math.max(hist[i + k], lo), hi));
      if (i) plot.lineTo(px, py); else plot.moveTo(px, py);
    }
    plot.stroke();
    plot.fillStyle = '#bbb'; plot.font = '24px Bahnschrift, "DIN Alternate", system-ui'; plot.textAlign = 'left'; plot.fillText(label, 10, y0 - 6);
    plot.fillStyle = '#fff'; plot.textAlign = 'right'; plot.fillText(now, W - 10, y0 - 6);
  }
  let nextUi = 0, frozen = false;
  function panel() {
    const now = performance.now();
    if (now < nextUi) return;
    nextUi = now + 90;
    const pcD = isCord() ? 0 : 1;
    let L = 0;
    for (let k = 0, x = jump.x; k < jump.n - 1; k++) L += Math.hypot(x[3 * k + 3] - x[3 * k], x[3 * k + 4] - x[3 * k + 1], x[3 * k + 5] - x[3 * k + 2]);
    const eps = L / BUNGEE.length - 1, taut = force > 0.02 * kg * G, emax = jump.emax, broke = jump.brokeAt >= 0;
    const state = jump.wet >= 0 ? 'In the water' : broke ? `${isCord() ? 'Cord' : 'Rope'} broke` : t < 0 ? `Leaps in ${num(-t)} s` : t < BUNGEE.push ? 'Leaping' : tFree === 0 ? 'Free fall' : vel.length() < 0.35 && Math.abs(force / (kg * G) - 1) < 0.08 ? 'Hanging' : force > kg * G ? `${isCord() ? 'Cord' : 'Rope'} slows the fall` : vel.y > 0.3 ? 'Flung upwards' : 'Bouncing';
    $('bst').innerHTML = `<div class="big"><b>${num(force / 1e3, 2)}</b><span>kN</span><span class="r${broke ? ' bad' : ''}">${state}</span></div>` + loadBar(broke ? 0 : jump.ratio) +
      kv([['speed', `${num(vel.length() * 3.6, 0)} km/h` + (resting ? '' : ` <span class="dim">top ${num(vMax * 3.6, 0)}</span>`)],
        [isCord() ? 'cord stretch' : 'rope stretch', `${taut ? `${num(100 * eps, pcD)}%` : 'slack'} <span class="dim">most ${num(100 * emax, pcD)}%</span>`],
        [isCord() ? 'cord length' : 'rope length', `${num(taut ? L : BUNGEE.length, 1)} m <span class="dim">${BUNGEE.length} m at rest</span>`],
        ...(resting ? [] : [['largest pull', `${num(peakF / 1e3, 2)} kN <span class="dim">${num(peakF / (kg * G))} g</span>`] as [string, string]]),
        ['head above the water', `${num(jumper.head.y, 1)} m` + (Number.isFinite(low) && !resting ? ` <span class="dim">least ${num(low, 1)}</span>` : '')]]) +
      (!isCord() ? '' : emax > 1.87 ? '<p class="say warn">Past 187% stretch the load is an estimate: a straight line to the maker\'s break load.</p>'
        : mat.trainedStrain && emax > mat.trainedStrain + 0.03 ? '<p class="say">Past 142% stretch the load comes straight from the fibre simulation, not from the learned model.</p>' : '');
    // (when the fall has been stopped)
    if (!resting && tFree > 0 && (broke || vel.y > 0)) tried.set(`${rope} ${cords}`, { rope, n: cords, peak: peakF, broke });
    showTried();
    plot.clearRect(0, 0, plot.canvas.width, plot.canvas.height);
    strip(32, 108, 1, 0, 53, '#8fd0e8', 'height (0–40 s)', `${num(jumper.head.y, 0)} m`);
    strip(180, 108, 2, 0, [4.5, 14, 30, 60].find((v) => peakF <= v * kg * G) ?? 100, '#f5d328', 'pull / weight', `${num(force / (kg * G), 1)} g`, 1);
  }

  let triedNow = '';
  function showTried() {
    const all = [...tried.values()], top = Math.max(1.25 * LIMIT, ...all.map((q) => 1.05 * q.peak));
    const last = tried.get(`${rope} ${cords}`), x = last ? last.peak / LIMIT : 0;
    const html = !all.length ? '' : `<div class="dim" style="margin-top:10px">Largest pull on this jumper, ${kg} kg</div>` + all.map((q) =>
      `<div class="rope"><div><span class="sw sw-${q.rope}"></span><span>${q.n} ${q.rope === 'shockcord' ? 'cords' : ROPES[q.rope].name.toLowerCase()}</span><span class="v">${num(q.peak / 1e3)} kN</span></div>` +
      `<div class="load"><i style="width:${100 * q.peak / top}%;background:var(--${q.peak > LIMIT ? 'bad' : q.peak > 0.75 * LIMIT ? 'warn' : 'ok'})"></i><u style="left:${100 * LIMIT / top}%"></u></div>` +
      `<small><span>${num(q.peak / (kg * G))} times the body weight</span><span>${q.broke ? '<span class="bad">broke</span>' : 'held'}</span></small></div>`).join('') +
      `<p class="say ${x > 1 ? 'bad' : 'dim'}">${x > 1 ? `${num(x)} times the limit: never catch a person with a rope like this. ` : ''}Line: 8 kN, the most a fall-arrest harness may put on a worker (US rule, OSHA). This jumper hangs by the ankles.</p>`;
    if (html !== triedNow) { triedNow = html; $('btr').innerHTML = html; }
  }

  function draw() {
    const x = jump.x;
    if (jump.wet >= 0) {
      if (t - jump.wet < 0.05) splash.group.position.set(jumper.head.x, 0, jumper.head.z);
      splash.update(t - jump.wet, kg / 75);
    } else splash.update(-1, 1);
    fray.update(x, jump.brokeAt, jump.n, visR * thin(Math.max(jump.brokeAt - 1, 0)), moved, jump.broken);
    cord.update(x, L0, jump.broken, visR, undefined, thin);
  }
  /** Rubber keeps its volume: a stretched bundle is thinner. */
  function thin(k: number) {
    if (!isCord()) return 1;
    const x = jump.x, o = 3 * k, l = Math.hypot(x[o + 3] - x[o], x[o + 4] - x[o + 1], x[o + 5] - x[o + 2]);
    return 1 / Math.sqrt(Math.max(l / L0[k], 1));
  }

  /** The close-up: from the moment the cord pulls, on the segment nearest to breaking (the one that
   *  will break, when the worker has already got there). */
  function drawCloseup(dt: number) {
    const broke = jump.brokeAt >= 0;
    closeup.show(active && closeIn.checked && (broke ? jump.wet < 0 || t < jump.wet + 0.6 : jump.ratio > (closeup.on ? 0.04 : 0.1)));
    if (!closeup.on) return;
    const k = broke ? jump.brokeAt : jump.breakK >= 0 ? jump.breakK : jump.weak;
    closeup.aim(String(jump.id), jump, k, broke ? 0.75 * visR : visR * thin(k), camera.position, jump.ratio, broke, isCord() ? `bundle of ${cords} cords` : `${rope} rope`, slowBy * (slowIn.checked ? 4 : 1), dt);
    closeup.render(renderer, scene);
  }

  describe();
  restart();
  while (!jump.ready && !failed) await new Promise((r) => setTimeout(r, 20));
  if (failed) throw new Error('the physics worker did not start');
  begin();

  // shaders compiled before the scene is shown, not in its first frames
  moveCamera(0); draw(); splash.group.visible = true;
  await renderer.compileAsync(scene, camera);
  cut = true;

  const old = { exposure: 1 };
  if (new URLSearchParams(location.search).has('debug')) {
    (window as unknown as { __bungee: unknown }).__bungee = {
      get jump() { return jump; }, get slow() { return slowBy; }, closeup, jumper, camera, scene, valley, sun, renderer, get t() { return t; }, ui,
      // runs the jump ahead without drawing (for pictures of a set moment)
      async skip(to: number) {
        frozen = true;
        while (!begun || t < to) {
          if (!begun) { if (jump.ready) begin(); else await new Promise((r) => setTimeout(r, 5)); continue; }
          if (jump.at + 4 < jump.made) play(1 / 60); else await new Promise((r) => setTimeout(r, 5));
        }
        cut = true;
      },
      camera0() { cut = true; },
      set freeze(on: boolean) { frozen = on; },
    };
  }
  return {
    get ready() { return jump.ready || failed; },
    enter() {
      syncChips();
      old.exposure = renderer.toneMappingExposure;
      renderer.toneMappingExposure = EXPOSURE;
      active = true;
      restart();
    },
    leave() {
      if (!active) return;
      active = false;
      renderer.toneMappingExposure = old.exposure;
      closeup.show(false);
    },
    render(dt: number) {
      if (!begun && jump.ready) begin();
      if (rest?.ready) showRest();
      moved = 0;
      // slower towards the break and back again after it
      const near = breakIn.checked ? ease((t - (jump.breakT - BEFORE - 0.05)) / 0.05) * (1 - ease((t - (jump.breakT + AFTER)) / 0.08)) : 0;
      slowBy = SLOW ** near;
      if (begun && !frozen) play(Math.min(dt, 0.1) / (slowIn.checked ? 4 : 1) / slowBy);
      moveCamera(dt);
      draw();
      panel();
      renderer.render(scene, camera);
      drawCloseup(dt);
    },
    resize() { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); },
  };
}
