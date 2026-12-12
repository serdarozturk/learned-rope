// Placeholder scene: confirms three.js + WebGPU run in the browser.
// The rope solver goes in src/ (phase 1/3).
import * as THREE from 'three/webgpu';

const hud = document.getElementById('hud')!;

const renderer = new THREE.WebGPURenderer({ antialias: true });
renderer.setSize(innerWidth, innerHeight);
renderer.setPixelRatio(devicePixelRatio);
document.body.appendChild(renderer.domElement);
await renderer.init();

const backend = (renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend ? 'WebGPU' : 'WebGL2 (fallback)';
hud.textContent = `three-rope · ${backend}`;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.01, 100);
camera.position.set(0, 0.5, 3);
scene.add(new THREE.HemisphereLight(0xffffff, 0x333333, 2));

// A static catenary-ish curve as a stand-in for the rope.
const pts = Array.from({ length: 64 }, (_, i) => {
  const t = i / 63 * 2 - 1;
  return new THREE.Vector3(t, Math.cosh(t * 1.2) * 0.4 - 0.4 - 0.3, 0);
});
const rope = new THREE.Mesh(
  new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 128, 0.02, 12),
  new THREE.MeshStandardMaterial({ color: 0xc9a46b, roughness: 0.8 }),
);
scene.add(rope);

addEventListener('resize', () => {
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});
renderer.setAnimationLoop(() => {
  rope.rotation.y += 0.003;
  renderer.render(scene, camera);
});
