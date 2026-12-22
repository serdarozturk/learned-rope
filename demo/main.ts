import * as THREE from 'three/webgpu';
import { startTensileViewer } from './tensile';
import { startInteractive } from './interactive';
import { FIBRE } from './labels';
import { hashKey, navigation } from './nav';
import { speedReadout } from './perf';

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
const fibres = hashKey() === FIBRE.key;
addEventListener('hashchange', () => { if ((hashKey() === FIBRE.key) !== fibres) location.reload(); });
if (fibres) nav.set(FIBRE.key);

const viewer = fibres ? await startTensileViewer(renderer, panel) : await startInteractive(renderer, panel, nav);
const clock = new THREE.Clock();

addEventListener('resize', () => {
  renderer.setSize(innerWidth, innerHeight);
  viewer.resize();
});
const speed = speedReadout(hud.querySelector('.fps')!);
renderer.setAnimationLoop(() => { viewer.render(Math.min(clock.getDelta(), 0.1)); speed(); });
