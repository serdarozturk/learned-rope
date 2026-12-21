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
hud.innerHTML = `learned-rope · <select id="mode">
  <option value="rope">İnteraktif ip (klasik fizik)</option>
  <option value="tensile">Çekme testi (lif seviyesi referans sim)</option>
</select> · ${backend}`;
const modeSel = hud.querySelector<HTMLSelectElement>('#mode')!;
modeSel.value = mode;
modeSel.onchange = () => { location.hash = modeSel.value; location.reload(); };

const viewer = mode === 'tensile' ? await startTensileViewer(renderer, panel) : await startInteractive(renderer, panel);
const clock = new THREE.Clock();

addEventListener('resize', () => {
  renderer.setSize(innerWidth, innerHeight);
  viewer.resize();
});
renderer.setAnimationLoop(() => viewer.render(Math.min(clock.getDelta(), 0.1)));
