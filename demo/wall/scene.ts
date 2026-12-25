// The break wall: up to 64 ropes of one product side by side, each catching the same falling weight. They
// differ only in where and how strong their weakest place is, so some break and some hold. The ropes are
// computed on the graphics card or on the processor (engines.ts), and the panel shows what each takes.
import * as THREE from 'three/webgpu';
import { weightSide } from '../rope/chain';
import type { GpuContext } from '../rope/gpuChain';
import { CLEARLY } from '../rope/trial';
import type { RopeMaterial } from '../rope/materials';
import { RopeMesh, lookOf } from '../rope/ropeMesh';
import { perf } from '../perf';
import { chips, num, syncChips } from '../ui';
import type { MassPlates, Workshop } from '../workshop';
import { CpuWall, GpuWall, threads, trial, type WallEngine, type Where } from './engines';
import { WALL, WALL_DT, wallRope } from './setup';

const N = WALL.nodes, M = N - 1;
const COUNTS = [1, 8, 16, 32, 64], MOST = 64, PER_ROW = 16;
const DX = 0.32, ROWS = [0.35, -0.35, 1.05, -1.05];      // the rack's beams (art/workshop/workshop.py, testrack), z
// weight (kg): least, most, and the start, at which 25-55 % of the ropes break in the
// first drop (tools/wall_test.ts); wider blocks than the most would touch their neighbours
const LOADS: Record<string, [number, number, number]> = { nylon: [60, 250, 150], polyester: [30, 200, 81], steel: [20, 150, 50] };
const NAMES: [string, string][] = [['nylon', 'Nylon'], ['polyester', 'Polyester'], ['steel', 'Steel']];
const HOLD = 0.8;                 // s on the screen before the weights are let go
const drawnRadius = (mat: RopeMaterial) => Math.max(mat.diameter, 0.009);   // seen from farther away than in the other scenes
const SPEEDS: [number, string][] = [[1, '4× slower'], [2, '2× slower'], [4, 'Real time']];   // steps of WALL_DT per picture
const PICTURE = 1000 / 60;        // ms
const AHEAD = 4;                  // steps under way at once, at most

export interface Wall { readonly ready: boolean; enter(): void; leave(): void; render(dt: number): void; dress(shop: Workshop, plates: MassPlates): void }

/** Many copies of a prop: an instanced mesh for each of its meshes. */
class Copies {
  readonly group = new THREE.Group();
  private parts: [THREE.InstancedMesh, THREE.Matrix4][] = [];
  private readonly m = new THREE.Matrix4();
  constructor(of: THREE.Object3D) {
    const o = of.clone();
    o.position.set(0, 0, 0); o.visible = true; o.updateMatrixWorld(true);
    o.traverse((q) => {
      if (!(q instanceof THREE.Mesh)) return;
      const i = new THREE.InstancedMesh(q.geometry, q.material, MOST);
      i.castShadow = q.castShadow; i.receiveShadow = true; i.frustumCulled = false;
      this.parts.push([i, q.matrixWorld.clone()]);
      this.group.add(i);
    });
  }
  set count(n: number) { for (const [i] of this.parts) i.count = n; }
  put(i: number, at: THREE.Matrix4) { for (const [q, own] of this.parts) q.setMatrixAt(i, this.m.multiplyMatrices(at, own)); }
  sent() { for (const [q] of this.parts) q.instanceMatrix.needsUpdate = true; }
}

export function createWall(scene: THREE.Scene, ui: HTMLElement, mats: RopeMaterial[], ctx: GpuContext | null): Wall {
  const group = new THREE.Group();
  group.visible = false;
  scene.add(group);
  let weights = new Copies(new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial({ color: 0x3a4048 })));
  let labels: Copies | null = null, clamps: Copies | null = null, plates: MassPlates | null = null;
  group.add(weights.group);
  const meshes: RopeMesh[] = [];

  ui.innerHTML = `
    <div class="chips ropes" role="group" aria-label="Rope">${NAMES.map(([k, n]) => `<button type="button" data-v="${k}"><span class="sw sw-${k}"></span>${n}</button>`).join('')}</div>
    <span class="dim">Ropes</span><select id="wn"></select>
    <span class="dim">Compute the ropes on</span><select id="ww"></select>
    <span class="dim">Speed</span><select id="wv"></select>
    <div class="slide"><div><span class="dim">Weight on each</span><b id="wkv"></b></div><input id="wk" type="range" step="1" aria-label="Weight on each rope"></div>
    <div class="act"><button id="wd" class="go" type="button" title="lift the weights of the ropes that held and drop them again; the ropes keep their loading history">Drop again</button><button id="wr" type="button" title="hang up new ropes, with other weak places">New ropes</button></div>
    <div class="tint"><label title="colour the ropes by tension over local strength"><input id="wc" type="checkbox"> Show tension in colour</label>
      <div class="legend" id="wl" style="display:none"><span>no load</span><span class="bar"></span><span>break</span></div></div>
    <div id="wb"></div><div id="wt"></div><div id="wh"></div>
    <details><summary>How is it computed?</summary><p>All ropes are the same product and get the same weight, let go half a metre above the point where the 1 m rope comes taut. The catch is over in a fraction of a second, so it can be shown slower than it is. The steps of the physics stay the same, and so do the breaks; in real time a picture just needs four times as many of them.
      Each piece of a rope has its own random strength, as in real rope, and the rope breaks where the load first passes it. A rope that held is weaker in the next drop: it has lost some of its give, so the weight is stopped more abruptly.
      The physics is the same on both computers. The graphics card takes all ropes at once; the processor shares them among ${threads()} threads. The times are for the ropes alone, the mean of the last second; they change with what the ropes do. To show 60 pictures per second they have to stay under ${num(PICTURE)} ms; otherwise the ropes move slower than they should, but break the same.<span id="wq"></span></p></details>`;
  const $ = <T extends HTMLElement>(id: string) => ui.querySelector<T>('#' + id)!;
  const nSel = $<HTMLSelectElement>('wn'), whereSel = $<HTMLSelectElement>('ww'), speedSel = $<HTMLSelectElement>('wv'), kgIn = $<HTMLInputElement>('wk'), heatIn = $<HTMLInputElement>('wc');
  for (const n of COUNTS) nSel.add(new Option(String(n), String(n)));
  nSel.value = '16';
  if (ctx) whereSel.add(new Option('Graphics card (GPU)', 'GPU'));
  whereSel.add(new Option('Processor (CPU)', 'CPU'));
  chips(nSel, 'Number of ropes'); chips(whereSel, 'Compute the ropes on');
  for (const [v, l] of SPEEDS) speedSel.add(new Option(l, String(v)));
  chips(speedSel, 'Speed');

  let active = false, key = 'nylon', kg = LOADS.nylon[2], first = 1, count = 16;
  let mat = mats[0], engine: WallEngine | null = null, strengths: Float64Array[] = [], at: [number, number][] = [];
  let per = 1, asked: number[] = [];      // steps per picture, and in each call under way
  let hold = HOLD, lifting = false, drop = 1, acc = 0, falling = 0;
  let broke: { rope: number; load: number; drop: number }[] = [], gone = new Set<number>(), drops: number[] = [];
  let drawn: Float32Array | null = null, fresh = false;
  // times (ms): of the last second of pictures, and the last mean on each computer for these ropes. (The
  // mean since the drop crept up for a minute with steel: its slack ropes in the fall cost little.)
  let recent: number[] = [], took: Partial<Record<Where, number>> = {};
  // how fast the ropes move, of the speed they should: over the last second
  let back = 0, since = 0, speed = 1, slowFor = 0, frames = 0, waits = 0;   // waits: frames that had to wait for the ropes

  const places = (n: number): [number, number][] => Array.from({ length: n }, (_, i) => {
    const row = Math.floor(i / PER_ROW), inRow = Math.min(PER_ROW, n - row * PER_ROW);
    return [((i % PER_ROW) - (inRow - 1) / 2) * DX, ROWS[row]];
  });

  // the first visit starts on the faster computer; from then on it is the visitor's choice
  let tried: Record<Where, number> | null = null, trying = false, chosen = false;
  async function tryBoth() {
    trying = true;
    try {
      await ctx!.ready;
      tried = await trial(ctx!, mats.find((m) => m.key === `${key}_learned`)!, kg, count, PICTURE / 4);
      if (!chosen) { whereSel.value = tried.CPU < CLEARLY * tried.GPU ? 'CPU' : 'GPU'; syncChips(); }
      $('wq').textContent = ` The scene opens on the graphics card unless the processor is clearly faster with ${count} ropes in a short trial; on this computer it ${tried.CPU < CLEARLY * tried.GPU ? 'is' : 'is not'}.`;
      if (import.meta.env.DEV) console.info(`trial, wall of ${count}: CPU ${tried.CPU.toFixed(1)}, GPU ${tried.GPU.toFixed(1)} ms a step`);      // (Infinity: not tried)
    } catch (e) { console.error('wall trial', e); }
    trying = false;
    if (active) build();
  }

  /** Hangs up the ropes and lets go after HOLD; the same ropes again unless `first` was raised. */
  function build() {
    if (trying) return;
    engine?.destroy();
    count = Number(nSel.value);
    mat = mats.find((m) => m.key === `${key}_learned`)!;
    const seeds = Array.from({ length: count }, (_, r) => first + r), ropes = seeds.map((s) => wallRope(mat, kg, s));
    strengths = ropes.map((c) => c.strength);
    at = places(count);
    engine = whereSel.value === 'GPU' && ctx ? new GpuWall(ctx, mat, kg, seeds, strengths) : new CpuWall(mat, kg, seeds);
    engine.done = (ms) => {
      const n = asked.shift() ?? 1;
      perf.steps += 24 * n; perf.where = engine!.where;
      if (engine!.where === 'CPU') { perf.ms += ms; perf.timed += n; }
      back++; fresh = true;
      if (falling > 0 && n === per) {
        recent.push(ms); if (recent.length > 60) recent.shift();
        took[engine!.where] = recent.reduce((a, b) => a + b) / recent.length;
      }
    };
    hold = HOLD; lifting = false; drop = 1; acc = falling = 0; recent = [];
    broke = []; gone = new Set(); drops = [0]; asked = [];
    back = 0; since = performance.now(); speed = 1; slowFor = frames = waits = 0;

    // what is drawn, at the start shape until the first step is back
    while (meshes.length < count) { const q = new RopeMesh(M, 4, 8); meshes.push(q); group.add(q.mesh); }
    const visR = drawnRadius(mat);
    meshes[0].setLook(lookOf(mat.key), visR / (mat.diameter / 2));
    meshes.forEach((q, r) => {
      if (r) q.shareLook(meshes[0]);
      q.setHeat(heatIn.checked);
      q.mesh.visible = r < count;
      if (r < count) q.mesh.position.set(at[r][0], 0, at[r][1]);
    });
    drawn = new Float32Array(3 * N * count);
    ropes.forEach((c, r) => drawn!.set(c.x, 3 * N * r));
    draw(drawn, new Float32Array(M * count), new Uint8Array(M * count));
    hang();
    show();
  }

  function hang() {
    if (!clamps) return;
    clamps.count = count;
    const m = new THREE.Matrix4();
    at.forEach(([x, z], r) => clamps!.put(r, m.makeTranslation(x, WALL.top, z)));
    clamps.sent();
  }

  const pose = new THREE.Matrix4(), col = new THREE.Color();
  function draw(x: Float32Array, tension: Float32Array, broken: Uint8Array) {
    const visR = drawnRadius(mat), side = weightSide(kg), L0 = new Float32Array(M).fill(WALL.length / M);
    for (const c of [weights, labels]) if (c) c.count = count;
    for (let r = 0; r < count; r++) {
      const own = x.subarray(3 * N * r, 3 * N * (r + 1)), s = strengths[r];
      meshes[r].update(own, L0, broken.subarray(M * r, M * (r + 1)), visR, heatIn.checked ? (k, out) => {
        const q = Math.min(tension[M * r + k] / s[k], 1);
        out.copy(col.setHSL((223 - 223 * q) / 360, 0.85, 0.35 + 0.25 * q));
      } : undefined, undefined, []);
      pose.makeScale(side, side, side).setPosition(own[3 * M] + at[r][0], own[3 * M + 1] - (side + mat.diameter) / 2, own[3 * M + 2] + at[r][1]);
      weights.put(r, pose); labels?.put(r, pose);
    }
    weights.sent(); labels?.sent();
  }

  const last: Record<string, string> = {};
  const put = (id: string, html: string) => { if (last[id] !== html) { last[id] = html; $(id).innerHTML = html; } };

  /** The break loads as a dot for each rope, over the product's stated break load. */
  function dots() {
    const W = 292, bins = 26, lo = 0.74, wide = 0.02, w = W / bins, base = 86;
    const inBin = new Array(bins).fill(0);
    const d = broke.map((b) => {
      const i = Math.min(bins - 1, Math.max(0, Math.floor((b.load / mat.mbl - lo) / wide)));
      return { b, i, j: inBin[i]++ };
    });
    const up = Math.min(9.5, 70 / Math.max(1, ...inBin)), X = (q: number) => (q - lo) / wide * w;
    const tick = (q: number) => `<text x="${X(q)}" y="${base + 13}" text-anchor="middle">${num(q * mat.mbl / 1e3)}</text>`;
    return `<svg viewBox="0 0 ${W} ${base + 17}" width="100%" role="img" aria-label="Load at which each broken rope broke" style="display:block;font-size:11px;fill:var(--dim)">
      <line x1="0" x2="${W}" y1="${base}" y2="${base}" stroke="#ffffff40"/><line x1="${X(1)}" x2="${X(1)}" y1="13" y2="${base}" stroke="#ffffff60" stroke-dasharray="3 3"/>
      <text x="${X(1)}" y="9" text-anchor="middle">rated break load</text>${[0.8, 0.9, 1, 1.1, 1.2].map(tick).join('')}
      ${d.map(({ b, i, j }) => `<circle cx="${(i + 0.5) * w}" cy="${base - 5.5 - j * up}" r="4.2" fill="var(--bad)" stroke="#0f1c21"><title>Rope ${b.rope + 1}: ${num(b.load / 1e3, 2)} kN, drop ${b.drop}</title></circle>`).join('')}</svg>`;
  }

  function show() {
    $('wkv').textContent = `${kgIn.value} kg`;
    const n = broke.length, now = drops[drops.length - 1];
    put('wb', `<div class="big"><b>${n}</b><span>of ${count} broke</span><span class="r">${hold > 0 ? `drop ${drop}…` : `drop ${drop}: ${now}`}</span></div>`);
    put('wh', `<div class="dim" style="margin-top:8px">Load at the break, kN</div>${dots()}`);
    // both computers on one scale, with the time of a picture marked
    const top = Math.max(2 * PICTURE, ...Object.values(took).map((v) => 1.05 * v)), who: Where[] = ctx ? ['GPU', 'CPU'] : ['CPU'];
    const row = (w: Where) => {
      const v = took[w], late = v !== undefined && v > PICTURE;
      return `<div class="rope"><div><span>${w}${w === 'CPU' ? ` <span class="dim">${Math.min(threads(), count)} thread${Math.min(threads(), count) > 1 ? 's' : ''}</span>` : ''}</span><span class="v">${v === undefined ? '–' : `${num(v)} ms`}</span></div>` +
        `<div class="load"><i style="width:${100 * (v ?? 0) / top}%;background:${late ? 'var(--warn)' : 'var(--ok)'}"></i><u style="left:${100 * PICTURE / top}%"></u></div>` +
        (v === undefined ? '<small>pick it above to measure</small>' : late ? `<small>longer than a picture lasts</small>` : '') + '</div>';
    };
    let say = '';
    const here = engine?.where ?? 'GPU', other: Where = here === 'GPU' ? 'CPU' : 'GPU', a = took[here], b = took[other];
    const better = !!ctx && (a !== undefined && b !== undefined ? b < a : !tried || tried[other] < 1.2 * tried[here]);
    if (engine?.failed) say = `<p class="say bad">The ropes could not be computed on the ${engine.where}.</p>`;
    else if (engine && !engine.ready) say = '<p class="say dim">Preparing the processor’s threads…</p>';
    else if (slowFor > 1.2) {
      const fit = COUNTS.filter((c) => c < count && c <= count * speed).pop();
      say = `<p class="say warn">The ropes move at ${Math.round(100 * speed)}% of their speed: this computer cannot keep up${fit ? `. Try ${fit} rope${fit > 1 ? 's' : ''}${better ? `, the ${other}` : ''}${per > 1 ? ' or slow motion' : ''}` : per > 1 ? '. Try slow motion' : ''}.</p>`;
    }
    put('wt', `<div class="dim" style="margin-top:10px">Time to compute one picture (line: ${num(PICTURE)} ms)</div>${who.map(row).join('')}${say}`);
  }

  /** What is new in the last step that came back. */
  function look() {
    const s = engine!.state!;
    for (let r = 0; r < count; r++) {
      if (gone.has(r)) continue;
      let cut = false;
      for (let k = M * r; k < M * (r + 1); k++) if (s.broken[k]) { cut = true; break; }
      if (cut) { gone.add(r); broke.push({ rope: r, load: s.peak[r], drop }); drops[drops.length - 1]++; }
    }
    draw(s.x, s.tension, s.broken);
  }

  const range = () => { const [a, b, c] = LOADS[key]; kgIn.min = String(a); kgIn.max = String(b); kgIn.value = String(kg = c); };
  const pickers = Array.from(ui.querySelectorAll<HTMLButtonElement>('.ropes button'));
  const press = () => { for (const b of pickers) b.setAttribute('aria-pressed', String(b.dataset.v === key)); };
  for (const b of pickers) b.onclick = () => { if (key === b.dataset.v) return; key = b.dataset.v!; took = {}; range(); press(); build(); };
  range(); press();
  nSel.onchange = () => { took = {}; build(); };
  whereSel.onchange = () => { chosen = true; build(); };
  speedSel.onchange = () => { per = Number(speedSel.value); took = {}; recent = []; slowFor = 0; };      // goes on where it is
  kgIn.oninput = () => { $('wkv').textContent = `${kgIn.value} kg`; };
  kgIn.onchange = () => { kg = Number(kgIn.value); build(); };
  $('wr').onclick = () => { first += MOST; build(); };
  $('wd').onclick = () => { if (hold <= 0) lifting = true; };
  heatIn.onchange = () => { for (const q of meshes) q.setHeat(heatIn.checked); $('wl').style.display = heatIn.checked ? '' : 'none'; fresh = !!engine?.state; };

  let nextShow = 0;
  return {
    get ready() { return !trying && (!engine || engine.ready || engine.failed); },
    enter() { active = true; group.visible = true; syncChips(); if (ctx && !tried && !trying) void tryBoth(); else build(); },
    leave() {
      if (!active) return;
      active = false; group.visible = false;
      engine?.destroy(); engine = null;
    },
    dress(shop, p) {
      group.remove(weights.group);
      plates = p;
      weights = new Copies(shop.weight); labels = new Copies(p.plates()); clamps = new Copies(shop.clamp);
      group.add(weights.group, labels.group, clamps.group);
      if (active && engine) { hang(); if (engine.state) fresh = true; else if (drawn) draw(drawn, new Float32Array(M * count), new Uint8Array(M * count)); }
    },
    render(dt) {
      plates?.write(kg);
      const e = engine;
      if (!e) return;
      if (e.ready && !e.failed) {
        if (lifting) {
          if (e.busy === 0) {
            if (e.state) look();
            e.lift(); lifting = false; hold = HOLD; falling = 0; drop++; drops.push(0); acc = 0;
          }
        } else {
          acc = Math.min(acc + dt, 0.07);
          while (acc >= 1 / 60 - 1e-6 && e.busy < AHEAD) {
            acc -= 1 / 60;
            if (hold > 0) { hold -= 1 / 60; if (hold <= 0) { e.release(); falling = 1; recent = []; } }
            const n = hold > 0 ? 1 : per;      // the held ropes settle the same way at every speed
            asked.push(n); e.step(WALL_DT, n);
          }
          frames++; if (acc >= 1 / 60) waits++;
        }
        const now = performance.now(), s = (now - since) / 1000;
        if (s > 1) {
          speed = Math.min(1, back / s / 60); back = 0; since = now;
          // (slow pictures slow the ropes down too, but fewer ropes would not help then)
          slowFor = speed < 0.9 && hold <= 0 && waits > 0.3 * frames ? slowFor + s : 0;
          frames = waits = 0;
        }
      }
      if (fresh && e.state) { fresh = false; look(); }
      if (performance.now() > nextShow) { nextShow = performance.now() + 120; show(); }
    },
  };
}
