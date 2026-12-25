import * as THREE from 'three/webgpu';
import { startTensileViewer } from './tensile';
import { startInteractive } from './interactive';
import { FIBRE } from './labels';
import { hashKey, navigation } from './nav';
import { perf, speedReadout } from './perf';
import { AutoResolution } from './resolution';
import { veil } from './veil';

void veil.cover(hashKey() || 'bungee');
const hud = document.getElementById('hud')!;
const panel = document.getElementById('panel')!;

const renderer = new THREE.WebGPURenderer({ antialias: true });
renderer.setSize(innerWidth, innerHeight);
renderer.setPixelRatio(devicePixelRatio);
document.body.appendChild(renderer.domElement);
await renderer.init();

const backend = (renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend ? 'WebGPU' : 'WebGL2 (fallback)';
// the fibre viewer or the scenes; going from one to the other reloads the page, so each starts clean
const nav = navigation(hud);
if (backend !== 'WebGPU') hud.querySelector('.be')!.textContent = backend;
// a driver reset takes the picture away for good; say so instead of leaving an empty page
const lost = renderer.onDeviceLost.bind(renderer);
renderer.onDeviceLost = (info) => {
  lost(info);
  const p = document.createElement('p');
  p.id = 'lost'; p.setAttribute('role', 'alert'); p.textContent = 'The connection to the graphics card was lost. Reload the page to go on.';
  document.body.append(p);
};
const fibres = hashKey() === FIBRE.key;
const leaves = () => (hashKey() === FIBRE.key) !== fibres;
addEventListener('hashchange', async () => { if (leaves()) { await veil.cover(hashKey() || 'bungee'); if (leaves()) location.reload(); } });
if (fibres) nav.set(FIBRE.key);

const viewer = fibres ? await startTensileViewer(renderer, panel) : await startInteractive(renderer, panel, nav);
const clock = new THREE.Clock();

// fewer pixels where the machine cannot keep up
const auto = new AutoResolution(() => devicePixelRatio, (r) => { renderer.setPixelRatio(r); perf.scale = auto.scale; });
auto.restart(performance.now());
addEventListener('sceneshown', () => auto.restart(performance.now(), 1000));
addEventListener('visibilitychange', () => auto.restart(performance.now(), 1000));

addEventListener('resize', () => {
  auto.restart(performance.now(), 1000);
  renderer.setPixelRatio(devicePixelRatio * auto.scale);
  renderer.setSize(innerWidth, innerHeight);
  viewer.resize();
});
const speed = speedReadout(hud.querySelector('.fps')!);
let pictures = 0;
renderer.setAnimationLoop(() => {
  viewer.render(Math.min(clock.getDelta(), 0.1));
  speed();
  if (!veil.on) auto.frame(performance.now());
  else if (fibres && !leaves() && ++pictures > 2) veil.lift();      // (the other scenes know themselves when they are ready)
});
