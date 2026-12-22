// The bungee jump: a person leaps from a bridge on a bundle of learned shock cords. One cord of the
// bundle is simulated with its share of the weight (demo/rope/bungeeShape.ts); the canyon, bridge
// and jumper come from Blender (art/bungee/). A scene of its own: real distances, daylight, its own
// cameras and panel.
//
// The cord runs on the CPU chain: one rope costs ~2 ms a frame, and the camera travels with the
// jumper at up to 20 m/s, where the GPU chain's read-back (one or two frames late, unevenly) shows
// as judder.
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Chain, G } from '../rope/chain';
import type { RopeMaterial } from '../rope/materials';
import { LOOKS, RopeMesh } from '../rope/ropeMesh';
import { BUNDLES, BUNGEE, bungeeStart, leapPath, rigBungee } from '../rope/bungeeShape';
import { SUN, loadValley } from './valley';
import { Jumper } from './jumper';

type View = 'film' | 'deck' | 'eyes' | 'free';
const VIEWS: [View, string][] = [['film', 'Takip kamerası'], ['deck', 'Köprüden'], ['eyes', 'Atlayanın gözünden'], ['free', 'Serbest kamera']];
const KG: [number, number] = [45, 110];
const EXPOSURE = 0.62;

export interface Bungee { enter(): void; leave(): void; render(dt: number): void; resize(): void }

const num = (v: number, d = 1) => v.toFixed(d).replace('.', ',');
const ease = (x: number) => { const t = Math.min(Math.max(x, 0), 1); return t * t * (3 - 2 * t); };

export async function createBungee(renderer: THREE.WebGPURenderer, ui: HTMLElement, mat: RopeMaterial): Promise<Bungee> {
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
  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.enabled = false;
  orbit.minDistance = 3; orbit.maxDistance = 90; orbit.enableDamping = true;

  // the bundle
  const cord = new RopeMesh(BUNGEE.nodes - 1, 4, 16);
  scene.add(cord.mesh);
  cord.mesh.receiveShadow = false;

  ui.innerHTML = `
    <div class="row"><select id="bv"></select><button id="bj"><b>Atla</b></button>
      <label title="zamanı dörtte bir hızda oynatır; fizik adımı da aynı oranda incelir"><input id="bs" type="checkbox"> ağır çekim ×4</label></div>
    <div class="row"><span style="width:62px">Atlayan</span>
      <input id="bk" type="range" min="${KG[0]}" max="${KG[1]}" value="75" style="flex:1"><span id="bkv" style="width:50px;text-align:right"></span></div>
    <div id="bst" style="line-height:1.5"></div>
    <canvas id="bc" width="640" height="300" style="margin-top:6px"></canvas>
    <div style="font-size:11px;color:#999;margin-top:6px" id="bn"></div>`;
  const $ = <T extends HTMLElement>(id: string) => ui.querySelector<T>('#' + id)!;
  const viewSel = $<HTMLSelectElement>('bv'), kgIn = $<HTMLInputElement>('bk'), slowIn = $<HTMLInputElement>('bs');
  for (const [k, l] of VIEWS) viewSel.add(new Option(l, k));
  const plot = $<HTMLCanvasElement>('bc').getContext('2d')!;

  let chain!: Chain, kg = 75, bundle: typeof BUNDLES[number] = BUNDLES[1], visR = 0.03;
  let t = 0;                       // s since the push-off started (the wait before it is negative)
  let low = Infinity, peakF = 0, vMax = 0, tFree = 0, seed = 1, acc = 0, active = false;
  let hist: number[] = [];         // t, height of the head, load (g) at 20 Hz
  const ring = new THREE.Vector3(), pull = new THREE.Vector3(), prev = new THREE.Vector3(), vel = new THREE.Vector3();
  const look = new THREE.Vector3(), focus = new THREE.Vector3();
  let force = 0, cut = true;       // cut: the camera jumps to its view in the next frame

  function restart() {
    kg = Number(kgIn.value);
    bundle = BUNDLES.find((b) => kg <= b.maxKg) ?? BUNDLES[BUNDLES.length - 1];
    chain = new Chain(mat, bungeeStart(), seed++);
    rigBungee(chain, kg, bundle.cords);
    chain.grab(chain.n - 1);
    t = -BUNGEE.hold; low = Infinity; peakF = vMax = tFree = force = 0; acc = 0; hist = [];
    // bundle radius: n round cords packed at ~0.8
    visR = 0.5 * mat.diameter * Math.sqrt(bundle.cords / 0.8);
    cord.setLook(LOOKS.bundle, 1);
    cord.mesh.castShadow = true;
    jumper.reset();
    readChain(0);
    prev.copy(ring); vel.set(0, 0, 0);
    jumper.update(ring, pull, 0, kg, t, 1 / 60);
    focus.copy(jumper.com);
    cut = true;
    $('bn').innerHTML = `Kordon: yan yana <b>${bundle.cords}</b> adet 8 mm kordon (${bundle.label} demet, en çok ${bundle.maxKg} kg), boyu ${BUNGEE.length} m. ` +
      'Paralel kordonlar yükü eşit paylaşır; biri, ağırlığın kendi payıyla öğrenilmiş modelle hesaplanır, kuvvet demet sayısıyla çarpılır. ' +
      'Demet, uzama modelin eğitildiği aralıkta (%140) kalacak biçimde seçilir. Atlayan, kordonun ucunda bir kütledir: hava direnci ve ' +
      'vücudun esnemesi yok, duruşu görseldir. Bu bir gösterimdir, güvenlik hesabı değildir.';
  }

  function readChain(dt: number) {
    const e = chain.n - 1, x = chain.x, o = 3 * e;
    ring.set(x[o], x[o + 1], x[o + 2]);
    pull.set(x[o - 3] - x[o], x[o - 2] - x[o + 1], x[o - 1] - x[o + 2]).normalize();
    force = chain.tension[e - 1] * bundle.cords;
    if (dt > 0) { vel.copy(ring).sub(prev).divideScalar(dt); prev.copy(ring); }
  }

  function step(h: number) {
    if (chain.held >= 0) {
      if (t >= BUNGEE.push) chain.release();
      else chain.heldTarget = leapPath(t + h);
    }
    chain.step(h);
    t += h;
    readChain(h);
    jumper.update(ring, pull, chain.held >= 0 ? 0 : force, kg, t, h);
    if (t > BUNGEE.push) {
      low = Math.min(low, jumper.head.y);
      peakF = Math.max(peakF, force); vMax = Math.max(vMax, vel.length());
      // (the cord's first tug, right after the leap, is not the catch)
      if (tFree === 0 && t > BUNGEE.push + 0.6 && force > 0.25 * kg * G) tFree = t;
    }
    if (t < 40 && (hist.length === 0 || t - hist[hist.length - 3] >= 0.05)) hist.push(t, jumper.head.y, chain.held >= 0 ? 1 : force / (kg * G));
  }

  // --- cameras
  const eyeP = new THREE.Vector3(), tgt = new THREE.Vector3(), A = new THREE.Vector3(), B = new THREE.Vector3(), m4 = new THREE.Matrix4();
  function moveCamera(dt: number) {
    const view = viewSel.value as View;
    orbit.enabled = view === 'free';
    let fov = 40;
    camera.up.set(0, 1, 0);
    if (view === 'eyes') {
      const { pos, dir, up } = jumper.eye;
      fov = 78;
      camera.position.copy(pos);
      // a little below straight ahead, where a jumper looks
      tgt.copy(dir).addScaledVector(up, -0.25).normalize();
      const q = new THREE.Quaternion().setFromRotationMatrix(m4.lookAt(A.set(0, 0, 0), tgt, up));
      if (cut) camera.quaternion.copy(q); else camera.quaternion.slerp(q, 1 - Math.exp(-dt / 0.06));
    } else if (view === 'deck') {
      fov = 52;
      camera.position.set(-0.75, 51.72, 1.12);
      look.copy(jumper.com);
      focus.lerp(look, cut ? 1 : 1 - Math.exp(-dt / 0.10));
      camera.lookAt(focus);
    } else if (view === 'free') {
      if (cut) { camera.position.set(26, 36, 24); orbit.target.set(2, 34, 0); }
      orbit.update();
      camera.position.y = Math.max(camera.position.y, 1.5);        // not under the water
    } else {
      // film: close on the platform, then out over the canyon and down with the jumper
      const s = ease((t - 0.15) / 1.5);
      A.set(4.1, 51.35, 3.5); B.set(13.5, Math.max(5, jumper.com.y * 0.84 + 8.5), 10.5);
      eyeP.copy(A).lerp(B, s);
      if (cut) camera.position.copy(eyeP); else camera.position.lerp(eyeP, 1 - Math.exp(-dt / 0.22));
      // look a little ahead of the fall and keep the cord in the picture
      look.copy(jumper.com); look.y += 0.4 + 2.2 * s;
      focus.lerp(look, cut ? 1 : 1 - Math.exp(-dt / 0.09));
      camera.lookAt(focus);
      fov = 34 + 8 * s;
    }
    cut = false;
    // the panel covers the left of the screen: shift the picture a little to the right
    const shift = view === 'eyes' ? 0 : Math.min(150, innerWidth * 0.1);
    camera.setViewOffset(innerWidth, innerHeight, -shift, 0, innerWidth, innerHeight);
    if (camera.fov !== fov) { camera.fov = fov; camera.updateProjectionMatrix(); }
  }
  viewSel.onchange = () => { cut = true; };
  kgIn.oninput = () => { $('bkv').textContent = `${kgIn.value} kg`; };
  kgIn.onchange = () => restart();
  $<HTMLButtonElement>('bj').onclick = () => restart();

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
    plot.fillStyle = '#bbb'; plot.font = '22px system-ui'; plot.textAlign = 'left'; plot.fillText(label, 10, y0 - 6);
    plot.fillStyle = '#fff'; plot.textAlign = 'right'; plot.fillText(now, W - 10, y0 - 6);
  }
  let nextUi = 0, frozen = false;
  function panel() {
    const now = performance.now();
    if (now < nextUi) return;
    nextUi = now + 90;
    const L = chain.ropeLength(), eps = L / BUNGEE.length - 1, taut = chain.held < 0 && force > 0.02 * kg * G;
    let emax = 0;
    for (const e of chain.epsMax) emax = Math.max(emax, e);
    const state = t < 0 ? `<b>${num(-t)} s</b> sonra atlıyor` : t < BUNGEE.push ? 'atlıyor' : tFree === 0 ? '<b>serbest düşüş</b>' : force > kg * G ? '<b>kordon yavaşlatıyor</b>' : vel.y > 0.3 ? 'yukarı fırlıyor' : 'sekiyor';
    const row = (a: string, b: string, c = '') => `<tr><td style="color:#aaa">${a}</td><td><b>${b}</b></td><td style="color:#999">${c}</td></tr>`;
    $('bst').innerHTML = `${state}<table style="width:100%;border-collapse:collapse;margin-top:2px">` +
      row('hız', `${num(vel.length() * 3.6, 0)} km/sa`, `en çok ${num(vMax * 3.6, 0)}`) +
      row('kordon', taut ? `%${num(100 * eps, 0)} uzamış` : 'gevşek', `en çok %${num(100 * emax, 0)}`) +
      row('çekme kuvveti', `${num(force / 1e3, 2)} kN`, `en çok ${num(peakF / 1e3, 2)} kN`) +
      row('başın sudan yüksekliği', `${num(jumper.head.y, 1)} m`, Number.isFinite(low) ? `en az ${num(low, 1)} m` : '') + '</table>' +
      (chain.brokeAt >= 0 ? '<span style="color:#f77"><b>KORDON KOPTU</b></span>' : '') +
      (mat.trainedStrain && emax > mat.trainedStrain ? '<span style="color:#fc6">⚠ modelin eğitim aralığının dışında, sonuç tahmini</span>' : '');
    plot.clearRect(0, 0, plot.canvas.width, plot.canvas.height);
    strip(32, 108, 1, 0, 53, '#7fb4ff', 'yükseklik (0–40 s)', `${num(jumper.head.y, 0)} m`);
    strip(180, 108, 2, 0, 3.5, '#ffb066', 'kordonun yükü / ağırlık', `${num(chain.held >= 0 ? 0 : force / (kg * G), 1)} g`, 1);
  }

  function draw() {
    const { L0, epsMax } = chain, x = chain.x;
    void epsMax;
    // rubber keeps its volume: a stretched bundle is thinner
    cord.update(x, L0, chain.broken, visR, undefined, (k) => {
      const o = 3 * k, l = Math.hypot(x[o + 3] - x[o], x[o + 4] - x[o + 1], x[o + 5] - x[o + 2]);
      return 1 / Math.sqrt(Math.max(l / L0[k], 1));
    });
  }

  kgIn.oninput(new Event('input'));
  restart();

  // shaders compiled before the scene is shown, not in its first frames
  moveCamera(0); draw();
  await renderer.compileAsync(scene, camera);
  cut = true;

  const old = { exposure: 1 };
  if (new URLSearchParams(location.search).has('debug')) {
    (window as unknown as { __bungee: unknown }).__bungee = {
      get chain() { return chain; }, orbit, jumper, camera, scene, valley, sun, renderer, get t() { return t; }, ui,
      // runs the jump ahead without drawing (for pictures of a set moment)
      skip(to: number) { while (t < to) step(1 / 60); },
      camera0() { cut = true; },
      set freeze(on: boolean) { frozen = on; },
    };
  }
  return {
    enter() {
      old.exposure = renderer.toneMappingExposure;
      renderer.toneMappingExposure = EXPOSURE;
      active = true;
      restart();
    },
    leave() {
      if (!active) return;
      active = false;
      renderer.toneMappingExposure = old.exposure;
      orbit.enabled = false;
    },
    render(dt: number) {
      const h = 1 / 60, slow = slowIn.checked ? 4 : 1;
      acc = Math.min(acc + dt, 0.1);
      while (acc >= h) { if (!frozen) step(h / slow); acc -= h; }
      moveCamera(dt);
      draw();
      panel();
      renderer.render(scene, camera);
    },
    resize() { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); },
  };
}
