import * as THREE from 'three/webgpu';
import { startTensileViewer } from './tensile';
import { startInteractive } from './interactive';

const hud = document.getElementById('hud')!;
const panel = document.getElementById('panel')!;

const renderer = new THREE.WebGPURenderer({ antialias: true });
renderer.setSize(innerWidth, innerHeight);
renderer.setPixelRatio(devicePixelRatio);
document.body.appendChild(renderer.domElement);
await renderer.init();

const backend = (renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend ? 'WebGPU' : 'WebGL2 (fallback)';
// mode from the URL hash; switching reloads the page so each mode starts clean
const mode = location.hash === '#tensile' ? 'tensile' : 'rope';
hud.innerHTML = `<span class="mark">learned-rope</span>
  <button type="button">${mode === 'tensile' ? 'Sahnelere dön' : 'Lif simülasyonu'}</button><span class="be">${backend === 'WebGPU' ? '' : backend}</span>`;
hud.querySelector('button')!.onclick = () => { location.hash = mode === 'tensile' ? '' : '#tensile'; location.reload(); };

const viewer = mode === 'tensile' ? await startTensileViewer(renderer, panel) : await startInteractive(renderer, panel);
const clock = new THREE.Clock();

addEventListener('resize', () => {
  renderer.setSize(innerWidth, innerHeight);
  viewer.resize();
});
renderer.setAnimationLoop(() => viewer.render(Math.min(clock.getDelta(), 0.1)));
