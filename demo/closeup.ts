// The close-up in the top right corner: a second camera on the point nearest to breaking (largest
// tension over local strength), drawn into a canvas of its own; and the frayed ends of a broken rope.
import * as THREE from 'three/webgpu';
import { tornEnd, type RopeLook } from './rope/ropeMesh';

const num = (v: number, d = 0) => v.toFixed(d).replace('.', ',');

export class Closeup {
  readonly camera = new THREE.PerspectiveCamera(24, 1.4, 0.004, 4000);
  readonly el = document.createElement('div');
  private readonly target: THREE.CanvasTarget;
  private readonly bar: HTMLElement; private readonly text: HTMLElement; private readonly slow: HTMLElement;
  // the rig: a point on the rope (coordinate s in nodes, or a torn end), the rope's direction there,
  // the way the camera stands off, and its up
  private s = 0; private k = 0; private want = 0; private waited = 0; private end = -1; private who = '';
  private readonly at = new THREE.Vector3(); private readonly dir = new THREE.Vector3(0, 1, 0);
  private readonly side = new THREE.Vector3(0, 0, 1); private readonly up = new THREE.Vector3(0, 1, 0);
  private readonly off = new THREE.Vector3(); private span = 0;
  on = false;

  constructor() {
    const e = this.el;
    e.style.cssText = 'position:fixed;top:10px;right:10px;width:min(30vw,336px);background:#0c0d0f;border:1px solid #ffffff38;border-radius:8px;overflow:hidden;color:#eee;font:12px system-ui;display:none;box-shadow:0 4px 18px #0009';
    e.innerHTML = '<canvas style="display:block;width:100%;aspect-ratio:1.4"></canvas><div data-s style="position:absolute;top:7px;left:7px;background:#d8432fe0;border-radius:4px;padding:2px 7px;font-weight:600;display:none"></div>' +
      '<div style="height:4px;background:#ffffff1c"><div data-b style="height:100%;width:0"></div></div><div data-t style="padding:5px 9px 6px;line-height:1.35"></div>';
    document.body.append(e);
    const c = e.querySelector('canvas')!;
    this.bar = e.querySelector('[data-b]')!; this.text = e.querySelector('[data-t]')!; this.slow = e.querySelector('[data-s]')!;
    this.target = new THREE.CanvasTarget(c);
    this.target.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.target.setSize(336, 240, false);
  }

  show(on: boolean) { if (on !== this.on) { this.on = on; this.el.style.display = on ? '' : 'none'; this.who = ''; } }

  /** Shows segment k of the chain c. The camera is fixed to the rope, like one that follows a person
   *  from behind: the point stays in the middle without any lag, and the camera turns with the rope,
   *  so however fast the rope moves it stands still in the picture and the world moves behind it. Only
   *  slow things are free: it slides along the rope to a new weakest point, comes round to the main
   *  camera's side (from), and levels itself. id: another one cuts; r: drawn radius of the rope;
   *  load: tension over strength; slow: 1 / speed of the scene. */
  aim(id: string, c: { x: ArrayLike<number>; n: number; broken: ArrayLike<number> }, k: number, r: number, from: THREE.Vector3, load: number, broke: boolean, name: string, slow: number, dt: number) {
    const x = c.x, fade = (tau: number) => 1 - Math.exp(-dt / tau);
    let cut = id !== this.who || (broke && this.end < 0 && Math.abs(this.s - k - 0.5) > 1);
    this.who = id;
    // another segment takes over only when it stays ahead for a while: two near-equal ones would
    // otherwise throw the picture to and fro
    if (k !== this.want) { this.want = k; this.waited = 0; } else this.waited += dt;
    if (cut || broke || this.waited > 0.3) this.k = k;
    if (!broke) this.end = -1;
    const P = V1, D = V2;
    if (!broke) {
      const to = this.k + 0.5;
      // along the rope to the new point; a far one is a cut
      if (cut || Math.abs(to - this.s) > 12) { this.s = to; cut = true; } else this.s += (to - this.s) * fade(0.2);
      const i = Math.min(Math.max(Math.floor(this.s), 0), c.n - 2), f = this.s - i, o = 3 * i;
      P.set(x[o] + f * (x[o + 3] - x[o]), x[o + 1] + f * (x[o + 4] - x[o + 1]), x[o + 2] + f * (x[o + 5] - x[o + 2]));
      const a = 3 * Math.max(i - 1, 0), b = 3 * Math.min(i + 2, c.n - 1);
      D.set(x[b] - x[a], x[b + 1] - x[a + 1], x[b + 2] - x[a + 2]);
      this.off.set(0, 0, 0);
    } else {
      // the torn end on the rope's fixed side (the first one, unless nothing is left of it)
      const first = this.end < 0;
      if (first) this.end = tornEnd(x, k, 0, c.n, c.broken, END) ? 0 : 1;
      tornEnd(x, k, this.end, c.n, c.broken, END);
      P.fromArray(END);
      const a = 3 * (this.end ? k + 1 : Math.max(k - 2, 0)), b = 3 * (this.end ? Math.min(k + 3, c.n - 1) : k);
      D.set(x[b] - x[a], x[b + 1] - x[a + 1], x[b + 2] - x[a + 2]);
      if (first && !cut) this.off.subVectors(this.at, P); else this.off.multiplyScalar(Math.exp(-dt / 0.25));
    }
    if (D.lengthSq() < 1e-12) D.copy(this.dir); else D.normalize();
    V3.copy(from).sub(P).normalize();
    if (cut) {
      this.dir.copy(D); this.up.set(0, 1, 0);
      this.side.copy(V3);
    } else {
      // turn with the rope (a loose end whips: more slowly there)
      V4.copy(this.dir).lerp(D, fade(broke ? 0.16 : 0.05)).normalize();
      if (V4.dot(this.dir) > -0.99) { Q1.setFromUnitVectors(this.dir, V4); this.side.applyQuaternion(Q1); this.up.applyQuaternion(Q1); this.dir.copy(V4); }
      V4.copy(V3).addScaledVector(this.dir, -V3.dot(this.dir));
      if (V4.length() > 0.25) this.side.lerp(V4.normalize(), fade(1.5));
      this.up.lerp(UP, fade(1.2));
    }
    this.side.addScaledVector(this.dir, -this.side.dot(this.dir));
    if (this.side.lengthSq() < 1e-6) this.side.set(this.dir.y, this.dir.z, this.dir.x).cross(this.dir);
    this.side.normalize();
    const span = r * (broke ? 21 : 16);
    this.span = cut ? span : this.span + (span - this.span) * fade(0.25);
    // after a break: a little past the end, where the other piece leaves
    this.at.copy(P).add(this.off);
    V5.copy(this.at).addScaledVector(this.dir, broke ? (this.end ? -1 : 1) * r * 3 * (1 - Math.min(this.off.length() / (r * 8), 1)) : 0);
    const cam = this.camera, dist = this.span / (2 * Math.tan((cam.fov * Math.PI) / 360));
    // a little from above along the rope, for depth
    V4.copy(this.side).addScaledVector(this.dir, 0.28 * (this.dir.dot(this.up) < 0 ? -1 : 1)).normalize();
    cam.position.copy(V5).addScaledVector(V4, dist);
    if (this.up.lengthSq() < 1e-4 || Math.abs(this.up.dot(V4)) > 0.98 * this.up.length()) this.up.copy(this.dir);
    cam.up.copy(this.up).normalize();
    cam.lookAt(V5);
    cam.near = dist * 0.2; cam.updateProjectionMatrix();
    const q = Math.min(load, 1);
    this.bar.style.width = `${100 * (broke ? 1 : q)}%`;
    this.bar.style.background = broke ? '#e2412c' : `hsl(${130 - 130 * q},75%,48%)`;
    this.text.innerHTML = broke ? `<b style="color:#ff8a78">KOPTU</b> · ${name}` : `<b>en zorlanan nokta</b> · ${name}<br>dayanımının <b>%${num(100 * q)}</b>'${q > 0.995 ? 'ü' : 'i'} kadar yük altında`;
    this.slow.style.display = slow > 1.5 ? '' : 'none';
    this.slow.textContent = `AĞIR ÇEKİM ×${num(slow)}`;
  }

  render(renderer: THREE.WebGPURenderer, scene: THREE.Scene) {
    if (!this.on) return;
    const main = renderer.getCanvasTarget();
    renderer.setCanvasTarget(this.target);
    renderer.render(scene, this.camera);
    renderer.setCanvasTarget(main);
  }
}
const V1 = new THREE.Vector3(), V2 = new THREE.Vector3(), V3 = new THREE.Vector3(), V4 = new THREE.Vector3(), V5 = new THREE.Vector3(), Q1 = new THREE.Quaternion();

// strands at a torn end: how many, their radius and length over the rope's radius, how far they open
const TORN: Record<RopeLook['pattern'], [number, number, number, number]> = {
  twist3: [42, 0.115, 2.6, 0.9], braid: [48, 0.10, 2.4, 0.8], strand: [7, 0.32, 2.2, 0.55], cord: [30, 0.10, 1.6, 0.8], bundle: [18, 0.20, 7.0, 0.7],
};

/** Two torn ends for one rope. The picture only: the simulated pieces end at the nodes. */
export class Fray {
  readonly group = new THREE.Group();
  private readonly ends: THREE.Mesh[] = [];
  private mat = new THREE.MeshStandardMaterial();
  private open = 0;

  constructor() { this.group.visible = false; for (let i = 0; i < 2; i++) { const m = new THREE.Mesh(new THREE.BufferGeometry(), this.mat); m.castShadow = m.receiveShadow = true; m.frustumCulled = false; this.ends.push(m); this.group.add(m); } }

  setLook(look: RopeLook) {
    this.mat.dispose();
    this.mat = new THREE.MeshStandardMaterial({ vertexColors: true, metalness: look.metalness, roughness: look.roughness });
    this.ends.forEach((m, i) => { m.geometry.dispose(); m.geometry = strands(look, i + 1); m.material = this.mat; });
    this.group.visible = false; this.open = 0;
  }

  /** Shows the ends of the rope broken at segment k; dt: simulated time. */
  update(x: ArrayLike<number>, k: number, n: number, r: number, dt: number, broken: ArrayLike<number>) {
    this.group.visible = k >= 0;
    if (k < 0) { this.open = 0; return; }
    this.open += (1 - this.open) * (1 - Math.exp(-dt / 0.012));       // springs open in ~10 ms
    this.ends.forEach((m, i) => {
      const e = i ? k + 1 : k, inner = i ? k + 2 : k - 1;            // the end's node, the next one inside
      m.visible = tornEnd(x, k, i, n, broken, END);
      if (!m.visible) return;
      m.position.set(END[0], END[1], END[2]);
      V1.set(x[3 * e] - x[3 * inner], x[3 * e + 1] - x[3 * inner + 1], x[3 * e + 2] - x[3 * inner + 2]).normalize();
      m.quaternion.setFromUnitVectors(UP, V1);
      const w = r * (0.85 + 0.15 * this.open);
      m.scale.set(w, r, w);
    });
  }
}
const UP = new THREE.Vector3(0, 1, 0), END = [0, 0, 0];

function strands(look: RopeLook, seed: number) {
  const [count, rad, len, open] = TORN[look.pattern], RING = 6, STEPS = 7;
  let s = seed * 7919;
  const rnd = () => { s = (s * 16807) % 2147483647; return s / 2147483647; };
  const pos: number[] = [], nrm: number[] = [], col: number[] = [], idx: number[] = [];
  const base = new THREE.Color(look.color), tracer = new THREE.Color(look.tracer), c = new THREE.Color();
  const P = new THREE.Vector3(), Q = new THREE.Vector3(), T = new THREE.Vector3(), A = new THREE.Vector3(), B = new THREE.Vector3();
  for (let i = 0; i < count; i++) {
    // sunflower packing over the section, then outward and round the lay as it goes
    const ring = Math.sqrt((i + 0.5) / count) * (1 - rad), a0 = i * 2.39996, L = len * (0.35 + 0.65 * rnd()), out = open * (0.3 + 0.9 * rnd()), lay = 0.5 * (rnd() + 0.4), droop = (rnd() - 0.5) * 0.9;
    c.copy(i % 7 === 2 ? tracer : base);
    if (look.pattern === 'cord' && i < count * 0.55) c.setHex(0xb9a58a);        // the rubber core
    c.multiplyScalar(0.8 + 0.35 * rnd());
    const curve = (t: number, v: THREE.Vector3) => { const g = ring + out * t * t * (0.35 + ring), a = a0 + lay * t; return v.set(Math.cos(a) * g + droop * t * t * t * 0.5, -0.25 + (L + 0.25) * t * (1 - 0.12 * out * t), Math.sin(a) * g); };
    const v0 = pos.length / 3;
    for (let j = 0; j <= STEPS; j++) {
      const t = j / STEPS;
      curve(t, P); curve(t + 0.02, Q); T.subVectors(Q, P).normalize();
      A.set(1, 0, 0).addScaledVector(T, -T.x).normalize(); B.crossVectors(T, A);
      const rr = rad * (j === STEPS ? 0.15 : 1 - 0.35 * t);
      for (let q = 0; q < RING; q++) {
        const th = (2 * Math.PI * q) / RING, cx = Math.cos(th), sx = Math.sin(th);
        const nx = A.x * cx + B.x * sx, ny = A.y * cx + B.y * sx, nz = A.z * cx + B.z * sx;
        pos.push(P.x + rr * nx, P.y + rr * ny, P.z + rr * nz); nrm.push(nx, ny, nz); col.push(c.r, c.g, c.b);
        if (j < STEPS) { const u = v0 + j * RING + q, w = v0 + j * RING + ((q + 1) % RING); idx.push(u, u + RING, w, w, u + RING, w + RING); }
      }
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nrm, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  g.setIndex(idx);
  return g;
}
