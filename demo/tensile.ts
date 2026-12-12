// Replay of the fiber-level tensile tests produced by ml/scripts/tensile.py.
// Each fiber segment is an instanced cylinder coloured by strain / break strain.
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

interface Meta {
  name: string; material: string; gauge: number;
  frames: number; particles: number; segments: number;
  strain: number[]; force: number[]; n_broken: number[];
  p0: number[]; p1: number[]; strand: number[]; radius: number[]; break_strain: number[];
  positions_bytes: number;
}

const SCALE = 10; // metres -> scene units, so a 6 cm sample is 0.6 units tall

export async function startTensileViewer(renderer: THREE.WebGPURenderer, ui: HTMLElement) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x15171a);
  const camera = new THREE.PerspectiveCamera(35, innerWidth / innerHeight, 0.01, 50);
  camera.position.set(0.9, 0.35, 0.9);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0.3, 0);
  controls.update();
  scene.add(new THREE.HemisphereLight(0xffffff, 0x404040, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(1, 2, 1.5);
  scene.add(sun);

  const clampMat = new THREE.MeshStandardMaterial({ color: 0x555a60, metalness: 0.6, roughness: 0.4 });
  const clampTop = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 0.03, 32), clampMat);
  const clampBottom = clampTop.clone();
  scene.add(clampTop, clampBottom);

  ui.innerHTML = `
    <div class="row"><select id="rope"></select>
      <button id="play">▶</button>
      <input id="frame" type="range" min="0" value="0" style="flex:1">
    </div>
    <div class="row" id="stats"></div>
    <canvas id="chart" width="320" height="150"></canvas>
    <div class="legend"><span>gerinim / kopma gerinimi:</span><span class="bar"></span><span>0 → 1</span></div>`;
  const sel = ui.querySelector<HTMLSelectElement>('#rope')!;
  const playBtn = ui.querySelector<HTMLButtonElement>('#play')!;
  const slider = ui.querySelector<HTMLInputElement>('#frame')!;
  const stats = ui.querySelector<HTMLDivElement>('#stats')!;
  const chart = ui.querySelector<HTMLCanvasElement>('#chart')!;

  const names: string[] = await (await fetch('/tensile/index.json')).json();
  for (const n of names) sel.add(new Option(n, n));

  let meta: Meta, pos: Float32Array, broken: Uint8Array, rest: Float32Array;
  let mesh: THREE.InstancedMesh | null = null;
  let frame = 0, playing = true, acc = 0;

  async function load(name: string) {
    sel.value = name;
    meta = await (await fetch(`/tensile/${name}.json`)).json();
    const buf = await (await fetch(`/tensile/${name}.bin`)).arrayBuffer();
    pos = new Float32Array(buf, 0, meta.positions_bytes / 4);
    broken = new Uint8Array(buf, meta.positions_bytes);
    rest = new Float32Array(meta.segments);
    for (let s = 0; s < meta.segments; s++) {
      const a = meta.p0[s] * 3, b = meta.p1[s] * 3;
      rest[s] = Math.hypot(pos[b] - pos[a], pos[b + 1] - pos[a + 1], pos[b + 2] - pos[a + 2]);
    }
    if (mesh) { scene.remove(mesh); mesh.geometry.dispose(); }
    const geo = new THREE.CylinderGeometry(1, 1, 1, 10, 1, false);
    geo.translate(0, 0.5, 0);
    mesh = new THREE.InstancedMesh(geo, new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0.2 }), meta.segments);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.frustumCulled = false;
    scene.add(mesh);
    const r = Math.max(...meta.radius) * SCALE * 6;
    clampTop.scale.set(r / 0.06, 1, r / 0.06);
    clampBottom.scale.copy(clampTop.scale);
    slider.max = String(meta.frames - 1);
    frame = 0; playing = true; playBtn.textContent = '⏸';
    // frame the rope as it is at the end of the test (it can be twice as long by then)
    show(meta.frames - 1);
    const h = Math.max(clampTop.position.y - clampBottom.position.y, 0.6);
    controls.target.set(0, (clampTop.position.y + clampBottom.position.y) / 2, 0);
    camera.position.set(h * 1.45, controls.target.y + h * 0.2, h * 1.45);
    controls.update();
    show(0);
  }

  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0);
  const a = new THREE.Vector3(), b = new THREE.Vector3(), d = new THREE.Vector3(), sc = new THREE.Vector3();
  const col = new THREE.Color();
  // rope axis is z in the simulation; show it vertical (y up)
  const toScene = (v: THREE.Vector3, o: number) => v.set(pos[o] * SCALE, pos[o + 2] * SCALE, -pos[o + 1] * SCALE);

  function heat(t: number) {
    t = Math.min(Math.max(t, 0), 1);
    return col.setHSL(0.62 - 0.62 * t, 0.85, 0.35 + 0.25 * t);
  }

  function show(f: number) {
    if (!mesh) return;
    frame = f;
    const base = f * meta.particles * 3;
    const fb = f * meta.segments;
    let zmin = Infinity, zmax = -Infinity;
    for (let s = 0; s < meta.segments; s++) {
      toScene(a, base + meta.p0[s] * 3);
      toScene(b, base + meta.p1[s] * 3);
      zmin = Math.min(zmin, a.y, b.y); zmax = Math.max(zmax, a.y, b.y);
      d.subVectors(b, a);
      const len = d.length();
      const rad = meta.radius[s] * SCALE;
      if (broken[fb + s]) {
        sc.set(0, 0, 0);
      } else {
        sc.set(rad, len, rad);
      }
      q.setFromUnitVectors(up, d.normalize());
      m.compose(a, q, sc);
      mesh.setMatrixAt(s, m);
      const strain = len / (rest[s] * SCALE) - 1;
      mesh.setColorAt(s, heat(strain / meta.break_strain[s]));
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    clampBottom.position.set(0, zmin + 0.012, 0);
    clampTop.position.set(0, zmax - 0.012, 0);
    slider.value = String(f);
    const F = meta.force[f];
    stats.textContent = `${meta.material} · uzama %${(meta.strain[f] * 100).toFixed(2)} · kuvvet ${F >= 1000 ? (F / 1000).toFixed(2) + ' kN' : F.toFixed(1) + ' N'} · kopan segment ${meta.n_broken[f]}`;
    drawChart();
  }

  function drawChart() {
    const g = chart.getContext('2d')!;
    const W = chart.width, H = chart.height, pad = 28;
    g.clearRect(0, 0, W, H);
    const xs = meta.strain, ys = meta.force;
    const xm = Math.max(...xs) || 1, ym = Math.max(...ys) || 1;
    const X = (v: number) => pad + (v / xm) * (W - pad - 8);
    const Y = (v: number) => H - pad + 4 - (Math.max(v, 0) / ym) * (H - pad - 8);
    g.strokeStyle = '#555'; g.lineWidth = 1;
    g.beginPath(); g.moveTo(pad, 4); g.lineTo(pad, H - pad + 4); g.lineTo(W - 4, H - pad + 4); g.stroke();
    g.fillStyle = '#999'; g.font = '10px system-ui';
    g.fillText(`${(xm * 100).toFixed(1)}%`, W - 34, H - 10);
    g.fillText(ym >= 1000 ? `${(ym / 1000).toFixed(1)} kN` : `${ym.toFixed(0)} N`, 2, 12);
    g.strokeStyle = '#e0b060'; g.lineWidth = 1.5; g.beginPath();
    xs.forEach((x, i) => (i ? g.lineTo(X(x), Y(ys[i])) : g.moveTo(X(x), Y(ys[i]))));
    g.stroke();
    g.fillStyle = '#fff'; g.beginPath(); g.arc(X(xs[frame]), Y(ys[frame]), 3.5, 0, 7); g.fill();
  }

  sel.onchange = () => load(sel.value);
  playBtn.onclick = () => { playing = !playing; playBtn.textContent = playing ? '⏸' : '▶'; };
  slider.oninput = () => { playing = false; playBtn.textContent = '▶'; show(+slider.value); };

  await load(names.includes('rope3') ? 'rope3' : names[0]);

  return {
    render(dt: number) {
      if (playing && meta) {
        acc += dt;
        if (acc > 1 / 30) {
          acc = 0;
          show(frame + 1 >= meta.frames ? 0 : frame + 1);
        }
      }
      controls.update();
      renderer.render(scene, camera);
    },
    resize() { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); },
  };
}
