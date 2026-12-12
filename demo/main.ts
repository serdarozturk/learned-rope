import * as THREE from 'three/webgpu';
import { startTensileViewer } from './tensile';

const hud = document.getElementById('hud')!;
const panel = document.getElementById('panel')!;

const renderer = new THREE.WebGPURenderer({ antialias: true });
renderer.setSize(innerWidth, innerHeight);
renderer.setPixelRatio(devicePixelRatio);
document.body.appendChild(renderer.domElement);
await renderer.init();

const backend = (renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend ? 'WebGPU' : 'WebGL2 (fallback)';
hud.textContent = `three-rope · çekme testi (referans sim) · ${backend}`;

const viewer = await startTensileViewer(renderer, panel);
const clock = new THREE.Clock();

addEventListener('resize', () => {
  renderer.setSize(innerWidth, innerHeight);
  viewer.resize();
});
renderer.setAnimationLoop(() => viewer.render(clock.getDelta()));
