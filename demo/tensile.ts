// Replay of the fibre-level pulls recorded by ml/scripts/replay.py: the simulation the learned model
// comes from. Each fibre piece is an instanced cylinder coloured by its strain over its breaking strain.
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { FIBRE } from './labels';
import { chips, kv, num } from './ui';

interface Meta {
  gauge: number; frames: number; particles: number; segments: number; peak: number;
  strain: number[]; force: number[]; broken_at: number[];     // broken_at: frame, -1: never
  p0: number[]; p1: number[]; radius: number[]; break_strain: number[];
}

const SCALE = 10;                      // metres -> scene units, so a 15 cm sample is 1.5 units long
const HOLD = 1.2;                      // s the last picture stays before the pull starts again
const kN = (f: number) => (f >= 1000 ? `${num(f / 1000, 2)} kN` : `${num(f, 0)} N`);

const ROPES: Record<string, { name: string; what: string; sw: string }> = {
  rope3: { name: 'Nylon', what: '6 mm 3-strand nylon', sw: 'nylon' },
  braid: { name: 'Polyester', what: '8 mm braided polyester', sw: 'polyester' },
  steel: { name: 'Steel', what: '5 mm steel strand of seven wires', sw: 'steel' },
  elastic: { name: 'Shock cord', what: '8 mm rubber in a sheath', sw: 'shockcord' },
};

export async function startTensileViewer(renderer: THREE.WebGPURenderer, ui: HTMLElement) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x20343b);
  const camera = new THREE.PerspectiveCamera(35, innerWidth / innerHeight, 0.01, 50);
  const controls = new OrbitControls(camera, renderer.domElement);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x2c3a3f, 1.7));
  const sun = new THREE.DirectionalLight(0xffffff, 2.4);
  sun.position.set(1, 2, 1.5);
  scene.add(sun);

  // the rope along x between two plates; the right one pulls
  const plate = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({ color: 0x4d6670, metalness: 0.3, roughness: 0.6 }));
  const pulled = plate.clone();
  const rail = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({ color: 0x24363c, metalness: 0.4, roughness: 0.6 }));
  const arrow = new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(), 0.1, 0xf5d328);
  const rig = new THREE.Group();
  rig.add(plate, pulled, rail, arrow);
  scene.add(rig);

  ui.innerHTML = `<h1>${FIBRE.title}</h1><button type="button" class="fold" title="close / open the panel" aria-label="close / open the panel">–</button>
    <p class="lead">${FIBRE.lead}</p>
    <select id="rope"></select>
    <div id="stats"></div>
    <canvas id="chart" width="584" height="260"></canvas>
    <div class="row player"><button id="play" type="button" aria-label="play / pause"></button><input id="frame" type="range" min="0" value="0" aria-label="Stretch"></div>
    <div class="legend"><span>strain of a fibre</span><span>none</span><span class="bar"></span><span>breaks</span></div>
    <details><summary>How is it computed?</summary><p>Every fibre bundle of a 15 cm piece of rope is a chain of rods that stretch, bend, twist, touch and rub on each other. A pull takes minutes on a graphics card, so this is a recording. Many such pulls, bends and cuts are what the learned model was trained on. The load is the mean over five cross-sections. The ends stay cool in colour because the clamps grip them there. One piece of rope is shown; others break a few percent earlier or later. The shock cord stops at 175% stretch: past that this simulation breaks at the clamps, not in the rope.</p></details>`;
  const q$ = <T extends Element>(s: string) => ui.querySelector<T>(s)!;
  const sel = q$<HTMLSelectElement>('#rope'), playBtn = q$<HTMLButtonElement>('#play'), slider = q$<HTMLInputElement>('#frame');
  const stats = q$<HTMLElement>('#stats'), chart = q$<HTMLCanvasElement>('#chart'), fold = q$<HTMLButtonElement>('.fold');

  const names: string[] = await (await fetch('/tensile/index.json')).json();
  for (const n of names) sel.add(new Option(ROPES[n]?.name ?? n, n));
  chips(sel, 'Rope', 'ropes');
  for (const b of Array.from(ui.querySelectorAll<HTMLElement>('.chips.ropes button'))) {
    const s = document.createElement('span');
    s.className = `sw sw-${ROPES[b.dataset.v!]?.sw}`;
    b.prepend(s);
  }

  let meta: Meta, pos: Float32Array, rest: Float32Array, order: number[] = [];
  let mesh: THREE.InstancedMesh | null = null;
  let frame = 0, playing = true, acc = 0, mid = 0, span = 1, plateSize = 0.2, job = 0;

  async function load(name: string) {
    const id = ++job;
    const m: Meta = await (await fetch(`/tensile/${name}.json`)).json();
    const buf = await (await fetch(`/tensile/${name}.bin`)).arrayBuffer();
    if (id !== job) return;                       // another rope was picked meanwhile
    meta = m;
    pos = new Float32Array(buf);
    order = meta.broken_at.filter((f) => f >= 0).sort((a, b) => a - b);
    rest = new Float32Array(meta.segments);
    for (let s = 0; s < meta.segments; s++) {
      const a = meta.p0[s] * 3, b = meta.p1[s] * 3;
      rest[s] = Math.hypot(pos[b] - pos[a], pos[b + 1] - pos[a + 1], pos[b + 2] - pos[a + 2]);
    }
    if (mesh) { rig.remove(mesh); mesh.geometry.dispose(); mesh.dispose(); }
    const geo = new THREE.CylinderGeometry(1, 1, 1, 10, 1, false);
    geo.translate(0, 0.5, 0);
    mesh = new THREE.InstancedMesh(geo, new THREE.MeshStandardMaterial({ roughness: 0.5, metalness: 0.15 }), meta.segments);
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.frustumCulled = false;
    rig.add(mesh);
    // the shock cord is almost three times as long at the end: frame the last picture
    const end = ends(meta.frames - 1), start = ends(0);
    let r = 0;
    for (let i = 0; i < meta.particles; i++) r = Math.max(r, Math.hypot(pos[3 * i], pos[3 * i + 1]));
    plateSize = 2.6 * r * SCALE + 0.12;
    mid = (Math.min(start[0], end[0]) + end[1]) / 2; span = end[1] - Math.min(start[0], end[0]);
    rail.scale.set(span + 0.2, 0.02, 0.6 * plateSize);
    rail.position.set(mid, -0.5 * plateSize - 0.01, 0);
    slider.max = String(meta.frames - 1);
    acc = 0; play(true); show(0); layout();
  }

  /** Where the rope starts and ends along its axis in a frame, scene units. */
  function ends(f: number) {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0, o = 3 * f * meta.particles + 2; i < meta.particles; i++, o += 3) { lo = Math.min(lo, pos[o]); hi = Math.max(hi, pos[o]); }
    return [lo * SCALE, hi * SCALE];
  }

  /** The whole travel in the part of the picture the panel leaves free. */
  function layout() {
    const wide = innerWidth > 700, free = wide && !ui.classList.contains('shut') ? innerWidth - 352 : innerWidth;
    const w = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.aspect * (free / innerWidth);
    const dist = Math.max((0.6 * span) / w, 2.5 * plateSize);
    camera.setViewOffset(innerWidth, innerHeight, -(innerWidth - free) / 2, wide ? 0 : -0.2 * innerHeight, innerWidth, innerHeight);
    controls.target.set(mid, 0, 0);
    camera.position.set(mid, 0.32 * dist, 0.95 * dist);
    controls.update();
  }

  const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0);
  const a = new THREE.Vector3(), b = new THREE.Vector3(), d = new THREE.Vector3(), sc = new THREE.Vector3(), col = new THREE.Color();
  const at = (v: THREE.Vector3, o: number) => v.set(pos[o + 2] * SCALE, pos[o] * SCALE, pos[o + 1] * SCALE);

  function show(f: number) {
    if (!mesh) return;
    frame = f;
    const base = 3 * f * meta.particles;
    for (let s = 0; s < meta.segments; s++) {
      at(a, base + 3 * meta.p0[s]); at(b, base + 3 * meta.p1[s]);
      d.subVectors(b, a);
      const len = d.length(), rad = meta.radius[s] * SCALE, gone = meta.broken_at[s] >= 0 && meta.broken_at[s] <= f;
      sc.set(gone ? 0 : rad, gone ? 0 : len, gone ? 0 : rad);
      mesh.setMatrixAt(s, m4.compose(a, q.setFromUnitVectors(up, d.normalize()), sc));
      const t = Math.min(Math.max((len / (rest[s] * SCALE) - 1) / meta.break_strain[s], 0), 1);
      mesh.setColorAt(s, col.setHSL(0.62 - 0.62 * t, 0.85, 0.35 + 0.25 * t));
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    const [lo, hi] = ends(f);
    plate.scale.set(0.02, plateSize, plateSize); pulled.scale.copy(plate.scale);
    plate.position.set(lo - 0.01, 0, 0); pulled.position.set(hi + 0.01, 0, 0);
    arrow.position.set(hi + 0.03, 0, 0);
    arrow.setLength(0.09 * span, 0.03 * span, 0.018 * span);
    slider.value = String(f);
    const F = meta.force[f], broken = order.filter((k) => k <= f).length;
    stats.innerHTML = `<div class="big"><b>${num(Math.max(F, 0) / 1000, 2)}</b><span>kN</span></div>` +
      kv([['rope', ROPES[sel.value]?.what ?? sel.value], ['stretch', `${num(100 * meta.strain[f], 1)}%`],
        [sel.value === 'elastic' ? 'largest load' : 'it broke at', kN(meta.peak)], ['broken pieces', String(broken)]]);
    drawChart();
  }

  function drawChart() {
    const g = chart.getContext('2d')!, W = chart.width, H = chart.height, L = 8, B = 34, T = 34;
    const xs = meta.strain, ys = meta.force, xm = Math.max(...xs), ym = meta.peak;
    const X = (v: number) => L + (v / xm) * (W - L - 12), Y = (v: number) => H - B - (Math.max(v, 0) / ym) * (H - B - T);
    g.clearRect(0, 0, W, H);
    g.strokeStyle = '#ffffff38'; g.lineWidth = 2;
    g.beginPath(); g.moveTo(L, T - 6); g.lineTo(L, H - B); g.lineTo(W - 12, H - B); g.stroke();
    g.fillStyle = '#9db0b1'; g.font = '22px Bahnschrift, "DIN Alternate", system-ui';
    g.textAlign = 'left'; g.fillText(`load, up to ${kN(ym)}`, L + 2, 20);
    g.textAlign = 'right'; g.fillText(`stretch, up to ${num(100 * xm, xm < 0.1 ? 1 : 0)}%`, W - 12, H - 8);
    const line = (n: number, c: string) => { g.strokeStyle = c; g.lineWidth = 3; g.beginPath(); for (let i = 0; i < n; i++) g.lineTo(X(xs[i]), Y(ys[i])); g.stroke(); };
    line(xs.length, '#f5d32850'); line(frame + 1, '#f5d328');
    g.fillStyle = '#fff'; g.beginPath(); g.arc(X(xs[frame]), Y(ys[frame]), 6, 0, 7); g.fill();
  }

  function play(on: boolean) { playing = on; playBtn.textContent = on ? 'Pause' : 'Play'; }
  sel.onchange = () => load(sel.value);
  playBtn.onclick = () => { play(!playing); if (playing && frame >= meta.frames - 1) show(0); };
  slider.oninput = () => { play(false); show(+slider.value); };
  fold.onclick = () => { fold.textContent = ui.classList.toggle('shut') ? '+' : '–'; layout(); };

  await load(names[0]);

  return {
    render(dt: number) {
      if (playing && meta) {
        acc += dt;
        const last = frame + 1 >= meta.frames;
        if (acc > (last ? HOLD : 1 / 24)) { acc = 0; show(last ? 0 : frame + 1); }
      }
      controls.update();
      renderer.render(scene, camera);
    },
    resize() { camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); if (meta) layout(); },
  };
}
