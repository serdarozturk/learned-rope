// The rope drawn as one smooth tube through the chain's nodes (Catmull-Rom between nodes,
// parallel-transport frames, rebuilt on the CPU each frame: ~4k vertices for 81 nodes), with a
// procedural surface per rope construction: a three-strand twist, a braid, the six outer wires of
// a 1x7 strand, a shock cord's braided sheath. The texture runs along the rest length, so a
// stretched rope shows its lay stretched. A broken segment ends both pieces with a flat cap.
import * as THREE from 'three/webgpu';
import { barAxes, type Bar } from './chain';

type Pattern = 'twist3' | 'braid' | 'strand' | 'cord' | 'bundle';
export interface RopeLook {
  color: number; tracer: number; metalness: number; roughness: number; pattern: Pattern;
  lay: number;   // m of rope per repeat of the pattern, at the real diameter
}

export const LOOKS: Record<string, RopeLook> = {
  // white three-strand nylon with a blue tracer (lay ~3.3 d)
  nylon: { color: 0xe9e5da, tracer: 0x2f6fb5, metalness: 0, roughness: 0.8, pattern: 'twist3', lay: 0.020 },
  // navy 16-carrier braided polyester cover with yellow carriers
  polyester: { color: 0x22407e, tracer: 0xd8b445, metalness: 0, roughness: 0.75, pattern: 'braid', lay: 0.024 },
  // galvanised 1x7 strand, six outer wires (lay ~10 d)
  steel: { color: 0xc4c9cf, tracer: 0x8a9098, metalness: 1, roughness: 0.32, pattern: 'strand', lay: 0.050 },
  // black braided sheath with a red tracer
  shockcord: { color: 0x1d1e21, tracer: 0xc83a32, metalness: 0, roughness: 0.55, pattern: 'cord', lay: 0.016 },
  // a bungee: many shock cords side by side, bound together every half metre
  bundle: { color: 0x26272b, tracer: 0xe06a1c, metalness: 0, roughness: 0.6, pattern: 'bundle', lay: 0.5 },
};
export const lookOf = (key: string) => LOOKS[key.replace(/_learned$/, '')] ?? LOOKS.nylon;

/** Colour and height (bump) textures of one pattern repeat: u along the rope, v around it. */
function patternTextures(look: RopeLook) {
  const W = 128, H = 128;
  const col = document.createElement('canvas'), hgt = document.createElement('canvas');
  col.width = hgt.width = W; col.height = hgt.height = H;
  const cc = col.getContext('2d')!, hc = hgt.getContext('2d')!;
  const ci = cc.createImageData(W, H), hi = hc.createImageData(W, H);
  const base = new THREE.Color(look.color), tr = new THREE.Color(look.tracer);
  const frac = (a: number) => a - Math.floor(a);
  // a strand of a band: height 0 at its edges, 1 on its crown
  const crown = (ph: number) => Math.sqrt(Math.max(Math.sin(Math.PI * ph), 0));
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const u = x / W, v = y / H;
    let h = 1, tracer = false, fibre = 0;
    if (look.pattern === 'twist3' || look.pattern === 'strand') {
      // right-hand lay: each strand goes once round per repeat
      const nS = look.pattern === 'twist3' ? 3 : 6;
      const a = (v - u) * nS, ph = frac(a);
      h = crown(ph);
      tracer = look.pattern === 'twist3' && Math.floor(frac(a / nS) * nS) === 0 && Math.abs(ph - 0.5) < 0.12;
      // yarns in a strand run at the opposite angle
      fibre = look.pattern === 'twist3' ? 0.12 * Math.sin(2 * Math.PI * (v + u) * 24) : 0.05 * Math.sin(2 * Math.PI * (v - u) * 40);
    } else if (look.pattern === 'bundle') {
      // parallel cords (a slow wander round the bundle), every fifth with a coloured fleck; a binding
      const nC = 16, a = (v + 0.012 * Math.sin(2 * Math.PI * u)) * nC, ph = frac(a), id = ((Math.floor(a) % nC) + nC) % nC;
      tracer = u < 0.075;
      h = tracer ? 0.75 + 0.25 * crown(frac(u / 0.075 * 5)) : 0.12 + 0.75 * crown(ph);
      fibre = tracer ? 0 : 0.10 * Math.sin(2 * Math.PI * (u * 40 + ph * 2)) + (id % 5 === 2 ? 0.45 * Number(frac(u * 20) < 0.5) : 0);
    } else {
      // two helix sets crossing, two over / two under (regular braid)
      const nC = look.pattern === 'braid' ? 8 : 12;
      const a = (v + u) * nC, b = (v - u) * nC;
      const over = (Math.floor(a) + Math.floor(b)) & 1;
      const ph = over ? frac(a) : frac(b);
      h = 0.25 + 0.75 * crown(ph) * crown(over ? frac(b) : frac(a)) ** 0.3;
      const carrier = over ? Math.floor(frac(a / nC) * nC) : Math.floor(frac(b / nC) * nC) + nC;
      tracer = look.pattern === 'braid' ? carrier % 4 === 1 : carrier === 3;
      fibre = 0.1 * Math.sin(2 * Math.PI * (over ? b : a) * 6);
    }
    const c = tracer ? tr : base;
    // the grooves of a light rope are lit from its own strands: less dark, or white nylon reads as grey
    const deep = look.pattern === 'twist3' ? 0.68 : 0.45, shade = Math.min(1, deep + (1 - deep) * h + (look.pattern === 'twist3' ? 0.6 : 1) * fibre);
    const o = 4 * (y * W + x);
    ci.data[o] = 255 * Math.pow(c.r, 1 / 2.2) * shade; ci.data[o + 1] = 255 * Math.pow(c.g, 1 / 2.2) * shade;
    ci.data[o + 2] = 255 * Math.pow(c.b, 1 / 2.2) * shade; ci.data[o + 3] = 255;
    const g = 255 * Math.max(0, Math.min(1, h + 0.5 * fibre));
    hi.data[o] = hi.data[o + 1] = hi.data[o + 2] = g; hi.data[o + 3] = 255;
  }
  cc.putImageData(ci, 0, 0); hc.putImageData(hi, 0, 0);
  const map = new THREE.CanvasTexture(col), bump = new THREE.CanvasTexture(hgt);
  for (const t of [map, bump]) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8; }
  map.colorSpace = THREE.SRGBColorSpace;
  return { map, bump };
}

const E = [0, 0, 0];
/** Where the piece before (side 0) or after (side 1) the broken segment k ends: half a segment past
 *  its last node, as long as the segment next to it is now, so the two ends meet at the moment of
 *  the break. Without a whole segment there: at the node (returns false). */
export function tornEnd(x: ArrayLike<number>, k: number, side: number, n: number, broken: ArrayLike<number>, out: number[]) {
  const e = 3 * (k + side), i = side ? k + 2 : k - 1;
  const whole = i >= 0 && i < n && !broken[side ? k + 1 : k - 1];
  for (let d = 0; d < 3; d++) out[d] = x[e + d] + (whole ? 0.5 * (x[e + d] - x[3 * i + d]) : 0);
  return whole;
}

export class RopeMesh {
  readonly mesh: THREE.Mesh;
  private readonly geo = new THREE.BufferGeometry();
  private readonly pos: Float32Array; private readonly nrm: Float32Array;
  private readonly uv: Float32Array; private readonly col: Float32Array;
  private readonly rings: number;
  private readonly P: Float32Array; private readonly T: Float32Array; private readonly rad: Float32Array;
  private readonly uRest: Float32Array; private readonly ringSeg: Int32Array;
  private ref = new THREE.Vector3(0, 0, 1);   // first frame normal, kept from frame to frame
  private natural: THREE.MeshStandardMaterial; private heat: THREE.MeshStandardMaterial;
  private textures: THREE.Texture[] = [];
  private layVis = 0.02;
  heatOn = false;

  constructor(readonly nSeg: number, readonly S = 4, readonly R = 12) {
    this.rings = nSeg * S + 3;   // start cap, nSeg * S + 1 body rings, end cap
    const nv = this.rings * (R + 1);
    this.pos = new Float32Array(3 * nv); this.nrm = new Float32Array(3 * nv);
    this.uv = new Float32Array(2 * nv); this.col = new Float32Array(3 * nv).fill(1);
    this.P = new Float32Array(3 * this.rings); this.T = new Float32Array(3 * this.rings);
    this.rad = new Float32Array(this.rings); this.uRest = new Float32Array(this.rings);
    this.ringSeg = new Int32Array(this.rings);
    const idx: number[] = [];
    for (let i = 0; i + 1 < this.rings; i++) for (let a = 0; a < R; a++) {
      const p = i * (R + 1) + a, q = p + R + 1;
      idx.push(p, q, p + 1, p + 1, q, q + 1);
    }
    this.geo.setIndex(idx);
    const attr = (arr: Float32Array, n: number) => new THREE.BufferAttribute(arr, n).setUsage(THREE.DynamicDrawUsage);
    this.geo.setAttribute('position', attr(this.pos, 3));
    this.geo.setAttribute('normal', attr(this.nrm, 3));
    this.geo.setAttribute('uv', attr(this.uv, 2));
    this.geo.setAttribute('color', attr(this.col, 3));
    this.natural = new THREE.MeshStandardMaterial();
    this.heat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.6 });
    this.mesh = new THREE.Mesh(this.geo, this.natural);
    this.mesh.frustumCulled = false;
    this.mesh.castShadow = this.mesh.receiveShadow = true;
  }

  /** Surface of a rope construction; visScale = drawn radius / real radius. */
  setLook(look: RopeLook, visScale: number) {
    for (const t of this.textures) t.dispose();
    const { map, bump } = patternTextures(look);
    this.textures = [map, bump];
    this.natural.dispose(); this.heat.dispose();
    this.natural = new THREE.MeshStandardMaterial({
      map, bumpMap: bump, bumpScale: 1.2, metalness: look.metalness, roughness: look.roughness,
    });
    this.heat = new THREE.MeshStandardMaterial({ vertexColors: true, bumpMap: bump, bumpScale: 1.2, roughness: 0.6 });
    this.mesh.material = this.heatOn ? this.heat : this.natural;
    // the drawn rope is thicker than the real one: scale the lay with it, so the lay angle stays
    this.layVis = look.lay * visScale;
  }

  /** The surface of another rope mesh, shared with it (many ropes of one kind). */
  shareLook(from: RopeMesh) {
    if (!this.shared) { this.natural.dispose(); this.heat.dispose(); this.shared = true; }
    this.natural = from.natural; this.heat = from.heat; this.layVis = from.layVis;
    this.mesh.material = this.heatOn ? this.heat : this.natural;
  }
  private shared = false;

  setHeat(on: boolean) { this.heatOn = on; this.mesh.material = on ? this.heat : this.natural; }

  /** Rebuild from node positions x (3n), rest lengths L0, broken flags; colour(k) gives a
   *  segment's heat colour (used when the heat view is on); thin(k) scales a segment's radius.
   *  solid: the bars the rope lies on, and the ground at y = 0; it is drawn on their surface. */
  update(x: ArrayLike<number>, L0: ArrayLike<number>, broken: ArrayLike<number>, visR: number,
    colour?: (k: number, out: THREE.Color) => void, thin?: (k: number) => number, solid?: readonly Bar[]) {
    const { S, R, nSeg, P, T, rad, uRest, ringSeg } = this;
    const n = nSeg + 1;
    const node = (i: number, d: number) => x[3 * i + d];
    const setRing = (r: number, px: number, py: number, pz: number, rr: number, u: number, k: number) => {
      P[3 * r] = px; P[3 * r + 1] = py; P[3 * r + 2] = pz; rad[r] = rr; uRest[r] = u; ringSeg[r] = k;
    };
    let u0 = 0;
    for (let k = 0; k < nSeg; k++) {
      const L = L0[k];
      for (let j = 0; j < S; j++) {
        const r = 1 + k * S + j, t = j / S, u = u0 + t * L;
        if (broken[k]) {
          // each piece ends in the middle of the broken segment (tornEnd): a ring and a flat cap
          const i = j <= 1 ? 0 : 1, whole = tornEnd(x, k, i, n, broken, E);
          setRing(r, E[0], E[1], E[2], whole && (j === 0 || j === 3) ? visR : 0, u0 + (whole ? 0.5 : i) * L, whole ? k - 1 + 2 * i : k);
          continue;
        }
        // uniform Catmull-Rom; a missing or broken neighbour is mirrored
        const t2 = t * t, t3 = t2 * t;
        const c0 = -0.5 * t3 + t2 - 0.5 * t, c1 = 1.5 * t3 - 2.5 * t2 + 1, c2 = -1.5 * t3 + 2 * t2 + 0.5 * t, c3 = 0.5 * t3 - 0.5 * t2;
        const p = [0, 0, 0];
        for (let d = 0; d < 3; d++) {
          const a = node(k, d), b = node(k + 1, d);
          const pa = k > 0 && !broken[k - 1] ? node(k - 1, d) : 2 * a - b;
          const pb = k + 2 < n && !broken[k + 1] ? node(k + 2, d) : 2 * b - a;
          p[d] = c0 * pa + c1 * a + c2 * b + c3 * pb;
        }
        // a piece starting at node k after a break: its first ring is full size
        setRing(r, p[0], p[1], p[2], visR, u, k);
      }
      u0 += L;
    }
    const last = 1 + nSeg * S;
    setRing(last, node(n - 1, 0), node(n - 1, 1), node(n - 1, 2), broken[nSeg - 1] ? 0 : visR, u0, nSeg - 1);
    setRing(0, node(0, 0), node(0, 1), node(0, 2), 0, 0, 0);
    setRing(last + 1, node(n - 1, 0), node(n - 1, 1), node(n - 1, 2), 0, u0, nSeg - 1);
    if (solid) this.layOn(solid, x, broken, visR);

    // tangents (central differences; coincident rings keep the previous one)
    let tx = 0, ty = 1, tz = 0;
    for (let r = 0; r < this.rings; r++) {
      const a = Math.max(r - 1, 0), b = Math.min(r + 1, this.rings - 1);
      let dx = P[3 * b] - P[3 * a], dy = P[3 * b + 1] - P[3 * a + 1], dz = P[3 * b + 2] - P[3 * a + 2];
      const l = Math.hypot(dx, dy, dz);
      if (l > 1e-9) { dx /= l; dy /= l; dz /= l; tx = dx; ty = dy; tz = dz; }
      T[3 * r] = tx; T[3 * r + 1] = ty; T[3 * r + 2] = tz;
    }
    // first non-degenerate tangent for the caps at the start
    for (let r = 0; r < this.rings; r++) {
      const a = Math.max(r - 1, 0), b = Math.min(r + 1, this.rings - 1);
      if (Math.hypot(P[3 * b] - P[3 * a], P[3 * b + 1] - P[3 * a + 1], P[3 * b + 2] - P[3 * a + 2]) > 1e-9) {
        for (let q = 0; q < r; q++) { T[3 * q] = T[3 * r]; T[3 * q + 1] = T[3 * r + 1]; T[3 * q + 2] = T[3 * r + 2]; }
        break;
      }
    }

    // parallel-transport frames, starting from last frame's first normal
    let nx = this.ref.x, ny = this.ref.y, nz = this.ref.z;
    const col = new THREE.Color();
    for (let r = 0; r < this.rings; r++) {
      tx = T[3 * r]; ty = T[3 * r + 1]; tz = T[3 * r + 2];
      const dt = nx * tx + ny * ty + nz * tz;
      let mx = nx - dt * tx, my = ny - dt * ty, mz = nz - dt * tz;
      let ml = Math.hypot(mx, my, mz);
      if (ml < 1e-6) {   // normal along the tangent: any perpendicular
        if (Math.abs(tx) < 0.9) { mx = 0; my = -tz; mz = ty; } else { mx = tz; my = 0; mz = -tx; }
        ml = Math.hypot(mx, my, mz);
      }
      nx = mx / ml; ny = my / ml; nz = mz / ml;
      if (r === 0) this.ref.set(nx, ny, nz);
      const bx = ty * nz - tz * ny, by = tz * nx - tx * nz, bz = tx * ny - ty * nx;
      if (colour && this.heatOn) colour(ringSeg[r], col); else col.setRGB(1, 1, 1);
      const rr = thin ? rad[r] * thin(ringSeg[r]) : rad[r], uu = uRest[r] / this.layVis;
      for (let a = 0; a <= R; a++) {
        const th = 2 * Math.PI * a / R, c = Math.cos(th), s = Math.sin(th);
        const ox = c * nx + s * bx, oy = c * ny + s * by, oz = c * nz + s * bz;
        const vi = r * (R + 1) + a;
        this.pos[3 * vi] = P[3 * r] + rr * ox; this.pos[3 * vi + 1] = P[3 * r + 1] + rr * oy; this.pos[3 * vi + 2] = P[3 * r + 2] + rr * oz;
        this.nrm[3 * vi] = ox; this.nrm[3 * vi + 1] = oy; this.nrm[3 * vi + 2] = oz;
        this.uv[2 * vi] = uu; this.uv[2 * vi + 1] = a / R;
        this.col[3 * vi] = col.r; this.col[3 * vi + 1] = col.g; this.col[3 * vi + 2] = col.b;
      }
    }
    for (const name of ['position', 'normal', 'uv', 'color']) this.geo.getAttribute(name).needsUpdate = true;
  }

  /** Moves the rings onto the bars and the ground. A segment wrapped round a bar is an arc in the solver
   *  (Chain.geom) but a chord between its nodes, which cuts the bar; and the rope is drawn thicker than
   *  it is, so even its nodes would lie too deep. The same path is laid here at the drawn radius:
   *  tangent, arc, tangent. */
  private layOn(bars: readonly Bar[], x: ArrayLike<number>, broken: ArrayLike<number>, visR: number) {
    const { P, S, nSeg } = this, TAU = 2 * Math.PI;
    for (const b of bars) {
      const [V, A] = barAxes(b), rv = b.r + visR;
      for (let k = 0; k < nSeg; k++) {
        const o = 3 * k, zm = 0.5 * (x[o + A] + x[o + 3 + A]);
        if (broken[k] || zm < b.z0 || zm > b.z1) continue;
        const px = x[o] - b.x, py = x[o + V] - b.y, qx = x[o + 3] - b.x, qy = x[o + 3 + V] - b.y;
        const ex = qx - px, ey = qy - py, ee = ex * ex + ey * ey;
        if (ee < 1e-14) continue;
        const t = Math.min(Math.max(-(px * ex + py * ey) / ee, 0), 1);
        const cx = px + t * ex, cy = py + t * ey, near = Math.hypot(cx, cy);
        if (near >= rv) continue;
        // the side it goes round: the one the chord passes on, or for a chord near the axis (a bar
        // thinner than a segment) the outer side of the bend its neighbours make
        let side = cx * ey - cy * ex;
        if (near < 0.5 * rv && k > 0 && k + 2 <= nSeg && !broken[k - 1] && !broken[k + 1]) {
          const nx = x[o] + x[o + 3] - x[o - 3] - x[o + 6], ny = x[o + V] + x[o + 3 + V] - x[o - 3 + V] - x[o + 6 + V];
          side = nx * ey - ny * ex;
        }
        const s = side < 0 ? -1 : 1;
        const dP = Math.max(Math.hypot(px, py), rv), dQ = Math.max(Math.hypot(qx, qy), rv);
        const aP = Math.atan2(py, px), alP = Math.acos(rv / dP), alQ = Math.acos(rv / dQ);
        const turn = s * (Math.atan2(qy, qx) - aP), th = turn - TAU * Math.floor(turn / TAU) - alP - alQ;
        if (th <= 0 || th > 1.5 * Math.PI) continue;
        const lP = Math.sqrt(dP * dP - rv * rv), lQ = Math.sqrt(dQ * dQ - rv * rv), all = lP + lQ + rv * th, g = aP + s * alP;
        for (let j = 0; j <= S; j++) {
          const r = 3 * (1 + k * S + j), l = (j / S) * all;
          // on the arc at angle a, or on the tangent at its start or end, d before or after it
          const a = g + s * Math.min(Math.max((l - lP) / rv, 0), th), d = l < lP ? l - lP : Math.max(l - lP - rv * th, 0);
          P[r] = b.x + rv * Math.cos(a) - s * d * Math.sin(a); P[r + V] = b.y + rv * Math.sin(a) + s * d * Math.cos(a);
        }
      }
      // what is still inside (curves next to a bar): straight out
      for (let r = 0; r < this.rings; r++) {
        const o = 3 * r, dx = P[o] - b.x, dy = P[o + V] - b.y, d = Math.hypot(dx, dy);
        if (d >= rv || d < 1e-6 || P[o + A] < b.z0 || P[o + A] > b.z1) continue;
        P[o] = b.x + dx * rv / d; P[o + V] = b.y + dy * rv / d;
      }
    }
    for (let r = 0; r < this.rings; r++) if (P[3 * r + 1] < visR) P[3 * r + 1] = visR;
  }

  dispose() {
    this.geo.dispose(); this.natural.dispose(); this.heat.dispose();
    for (const t of this.textures) t.dispose();
  }
}
