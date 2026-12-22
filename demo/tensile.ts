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

  // Everything of the test lives in `rig`, in rig coordinates with the rope axis along +y.
  // Vertical view: rig as is (jaws top and bottom). Horizontal view: rig turned so +y points
  // right; the rope is pinned to a fixed left panel and pulled by a right panel on a rail.
  // There is no gravity in the test, so both views show the same physics.
  const rig = new THREE.Group();
  scene.add(rig);
  const clampMat = new THREE.MeshStandardMaterial({ color: 0x555a60, metalness: 0.6, roughness: 0.4 });
  const clampTop = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 0.03, 32), clampMat);
  const clampBottom = clampTop.clone();
  rig.add(clampTop, clampBottom);
  const panelMat = new THREE.MeshStandardMaterial({ color: 0x3b4f6b, metalness: 0.3, roughness: 0.6 });
  const panelFixed = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), panelMat);
  const panelMoving = panelFixed.clone();
  const rail = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1),
    new THREE.MeshStandardMaterial({ color: 0x2a2d31, metalness: 0.5, roughness: 0.5 }));
  const arrow = new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), new THREE.Vector3(), 0.1, 0xe0b060);
  rig.add(panelFixed, panelMoving, rail, arrow);
  let horizontal = true;
  let panelSize = 0.2, extent = { lo: 0, hi: 0.6 };

  ui.innerHTML = `
    <div class="row"><select id="rope"></select>
      <select id="view"><option value="h">Yatay · iki panel</option><option value="v">Dikey · çeneler</option></select>
      <button id="play">▶</button>
      <input id="frame" type="range" min="0" value="0" style="flex:1">
    </div>
    <div class="row" id="stats"></div>
    <canvas id="chart" width="320" height="150"></canvas>
    <div class="legend"><span>gerinim / kopma gerinimi:</span><span class="bar"></span><span>0 → 1</span></div>`;
  const sel = ui.querySelector<HTMLSelectElement>('#rope')!;
  const viewSel = ui.querySelector<HTMLSelectElement>('#view')!;
  const playBtn = ui.querySelector<HTMLButtonElement>('#play')!;
  const slider = ui.querySelector<HTMLInputElement>('#frame')!;
  const stats = ui.querySelector<HTMLDivElement>('#stats')!;
  const chart = ui.querySelector<HTMLCanvasElement>('#chart')!;

  const names: string[] = await (await fetch('/tensile/index.json')).json();
  const NAMES: Record<string, string> = { rope3: 'Naylon, 3 kollu', braid: 'Polyester, örgü', steel: 'Çelik halat', elastic: 'Şok kordonu' };
  for (const n of names) sel.add(new Option(NAMES[n] ?? n, n));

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
    if (mesh) { rig.remove(mesh); mesh.geometry.dispose(); }
    const geo = new THREE.CylinderGeometry(1, 1, 1, 10, 1, false);
    geo.translate(0, 0.5, 0);
    mesh = new THREE.InstancedMesh(geo, new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0.2 }), meta.segments);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.frustumCulled = false;
    rig.add(mesh);
    const r = Math.max(...meta.radius) * SCALE * 6;
    clampTop.scale.set(r / 0.06, 1, r / 0.06);
    clampBottom.scale.copy(clampTop.scale);
    slider.max = String(meta.frames - 1);
    frame = 0; playing = true; playBtn.textContent = '⏸';
    // the rope can be twice as long at the end of the test: size the rig to the last frame
    show(meta.frames - 1);
    extent = { lo: clampBottom.position.y, hi: clampTop.position.y };
    show(0);
    extent.lo = Math.min(extent.lo, clampBottom.position.y);
    panelSize = Math.max(r * 5, 0.12);
    layout();
  }

  // place the rig for the current view and frame the camera on the whole test
  function layout() {
    const h = Math.max(extent.hi - extent.lo, 0.6);
    const mid = (extent.hi + extent.lo) / 2;
    const t = 0.012;
    panelFixed.visible = panelMoving.visible = rail.visible = arrow.visible = horizontal;
    panelFixed.scale.set(panelSize, t, panelSize);
    panelMoving.scale.copy(panelFixed.scale);
    // rail under the panels (rig +x is world down once the rig is turned)
    rail.scale.set(0.02, extent.hi - extent.lo + 0.2 * panelSize + 2 * t, panelSize * 0.6);
    rail.position.set(panelSize / 2 + 0.01, mid, 0);
    if (horizontal) {
      rig.rotation.set(0, 0, -Math.PI / 2);   // rig +y -> world +x
      rig.position.set(-mid, 0, 0);           // centre the test on the origin
      // fit the whole travel (panel to panel at the end of the test) into the view width,
      // aim slightly above so the test sits below the control panel
      const tanH = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.aspect;
      const dist = Math.max(h * 1.1, (0.62 * h) / tanH);
      controls.target.set(0, dist * 0.1, 0);
      camera.position.set(0, dist * 0.3, dist);
    } else {
      rig.rotation.set(0, 0, 0);
      rig.position.set(0, 0, 0);
      controls.target.set(0, mid, 0);
      camera.position.set(h * 1.45, mid + h * 0.2, h * 1.45);
    }
    controls.update();
    show(frame);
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
    if (horizontal) {
      panelFixed.position.set(0, zmin - 0.006, 0);
      panelMoving.position.set(0, zmax + 0.006, 0);
      arrow.position.set(0, zmax + 0.02, 0);
      arrow.setLength(Math.max(panelSize * 0.6, 0.06), 0.025, 0.018);
    }
    slider.value = String(f);
    const F = meta.force[f];
    stats.textContent = `uzama %${(meta.strain[f] * 100).toFixed(1)} · kuvvet ${F >= 1000 ? (F / 1000).toFixed(2) + ' kN' : F.toFixed(0) + ' N'} · kopan lif parçası ${meta.n_broken[f]}`.replace(/\./g, ',');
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
  viewSel.onchange = () => { horizontal = viewSel.value === 'h'; layout(); };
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
    resize() { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); if (meta) layout(); },
  };
}
