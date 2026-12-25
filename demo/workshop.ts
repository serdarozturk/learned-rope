// The laboratory scenes' setting: a workshop with path-traced light baked into its textures, and the
// props the ropes hang from, pull and wrap round (made in Blender, art/workshop/). The props are
// lit in real time and cast shadows; the room only receives them.
import * as THREE from 'three/webgpu';
import { texture } from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js';

const DIR = import.meta.env.BASE_URL + 'workshop/';
const SCALE = 3.0;       // stored colour = radiance x SCALE (art/workshop/pack.py)
const GAIN = 2.0;        // the room's exposure
const REFLECT = 3.2;     // the props' share of the same light: more, so that ropes and weights stand out
export const ROOM = { x0: -12, x1: 15, z0: -5, z1: 9, h: 6.2 };
const BOARD_Z = -2.2;
const WHEEL_R = 0.42;

export type Stand = 'beam' | 'rack' | 'posts' | 'bar' | 'pole' | 'tow' | null;
export interface Workshop {
  /** Shows the scene's props; clampX: where ropes are tied to the beam. */
  show(stand: Stand, clampX: number[]): void;
  /** The bar's trestles and tie post, taller by dy (m). */
  raiseBar(dy: number): void;
  /** The tug's hitches at x. */
  tug(x: number): void;
  weight: THREE.Mesh | THREE.Group;     // in a 1 m cube
  clamp: THREE.Object3D;                // the rope is tied at its origin
}

const image = async (n: string) => {
  const t = await new THREE.TextureLoader().loadAsync(DIR + n);
  t.colorSpace = THREE.SRGBColorSpace; t.flipY = false; t.anisotropy = 8;
  return t;
};

export async function loadWorkshop(renderer: THREE.WebGPURenderer, scene: THREE.Scene,
  at: { beamY: number; postX: number; anchor: number[]; stake: number[] }): Promise<Workshop> {
  const gl = new GLTFLoader();
  const [room, props, env, floor, wall, board, clutter, shell] = await Promise.all([
    gl.loadAsync(DIR + 'room.glb'), gl.loadAsync(DIR + 'props.glb'), new HDRLoader().loadAsync(DIR + 'env.hdr'),
    image('floor.webp'), image('wall.webp'), image('board.webp'), image('clutter.webp'), image('shell.webp'),
  ]);
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromEquirectangular(env).texture;
  scene.environmentIntensity = REFLECT;
  pmrem.dispose(); env.dispose();

  // --- the room
  const maps: Record<string, THREE.Texture> = { floor, wall, board, clutter, shell };
  const shade = new THREE.ShadowNodeMaterial({ color: 0x05070a, opacity: 0.55, transparent: true, depthWrite: false });
  shade.polygonOffset = true; shade.polygonOffsetFactor = shade.polygonOffsetUnits = -2;
  const faint = shade.clone(); faint.opacity = 0.3;    // on the board: a rope's shadow must not pass for a rope
  const get = (g: THREE.Object3D, n: string) => {
    const o = g.getObjectByName(n);
    if (!o) throw new Error('workshop: no ' + n);
    return o as THREE.Mesh;
  };
  for (const n of ['floor', 'wall', 'board', 'clutter', 'shell', 'windows', 'lamps']) {
    const o = get(room.scene, n), m = new THREE.MeshBasicNodeMaterial();
    if (maps[n]) m.colorNode = texture(maps[n]).mul(GAIN / SCALE);
    else m.color.setRGB(...(n === 'windows' ? [2.2, 2.7, 3.3] : [5, 4.4, 3.5]) as [number, number, number]);
    o.material = m;
    if (n === 'floor' || n === 'board') {          // the props' shadows, over the baked light
      const s = new THREE.Mesh(o.geometry, n === 'floor' ? shade : faint);
      s.receiveShadow = true; s.renderOrder = 1;
      o.add(s);
    }
  }
  scene.add(room.scene);

  // --- the props
  props.scene.updateMatrixWorld(true);
  const take = (n: string) => {
    const o = get(props.scene, n);
    o.traverse((q) => { q.castShadow = q.receiveShadow = true; });
    return o;
  };
  const put = (o: THREE.Object3D, x: number, y: number, z: number, turn = 0) => { o.position.set(x, y, z); o.rotation.y = turn; return o; };
  const post = take('post');
  const stands: Record<Exclude<Stand, null>, THREE.Object3D[]> = {
    beam: [take('gantry')],
    rack: [take('testrack')],
    posts: [put(post, -at.postX, 0, 0), put(post.clone(), at.postX, 0, 0, Math.PI)],
    bar: [take('barstand'), put(take('anchor'), at.anchor[0], 0, 0)],
    pole: [take('bollard'), put(take('ring'), at.stake[0], 0, at.stake[1])],
    tow: [take('tug')],
  };
  // legs grow above their braces: every vertex higher than 1.7 m moves up
  const tall: [THREE.BufferAttribute, Float32Array][] = [];
  for (const o of stands.bar) o.traverse((q) => {
    const g = (q as THREE.Mesh).geometry;
    if (g) tall.push([g.attributes.position as THREE.BufferAttribute, Float32Array.from(g.attributes.position.array)]);
  });
  let raised = 0;
  const clamps = Array.from({ length: 4 }, (_, i) => put(i ? get(props.scene, 'clamp').clone() : take('clamp'), 0, at.beamY, 0));
  const wheels = [0, 1, 2, 3].map((i) => get(props.scene, 'wheel_' + i));
  const weight = take('weight');
  weight.removeFromParent();
  for (const o of [...Object.values(stands).flat(), ...clamps]) { o.visible = false; scene.add(o); }

  return {
    weight, clamp: clamps[0],
    show(stand, clampX) {
      for (const [k, list] of Object.entries(stands)) for (const o of list) o.visible = k === stand;
      clamps.forEach((c, i) => { c.visible = stand === 'beam' && i < clampX.length; if (c.visible) c.position.x = clampX[i]; });
    },
    raiseBar(dy) {
      if (dy === raised) return;
      raised = dy;
      for (const [a, y0] of tall) {
        for (let i = 1; i < y0.length; i += 3) a.array[i] = y0[i] + (y0[i] > 1.7 ? dy : 0);
        a.needsUpdate = true;
      }
      for (const o of stands.bar) o.traverse((q) => { (q as THREE.Mesh).geometry?.computeBoundingSphere(); });
    },
    tug(x) {
      stands.tow[0].position.x = x;
      for (const w of wheels) w.rotation.z = -x / WHEEL_R;
    },
  };
}

/** Keeps the camera inside the room, and in front of the measuring board unless it is past its ends. */
export function keepInside(p: THREE.Vector3) {
  p.x = Math.min(Math.max(p.x, ROOM.x0 + 0.4), ROOM.x1 - 0.4);
  p.y = Math.min(Math.max(p.y, 0.06), ROOM.h - 1.0);
  p.z = Math.min(Math.max(p.z, BOARD_Z + 0.25), ROOM.z1 - 0.4);
}

/** The mass written on a weight's four plates (one picture for all weights). */
export class MassPlates {
  readonly material: THREE.MeshStandardMaterial;
  private readonly c = document.createElement('canvas');
  private readonly tex: THREE.CanvasTexture;
  private text = ''; private when = 0;

  constructor() {
    this.c.width = 256; this.c.height = 170;
    this.tex = new THREE.CanvasTexture(this.c);
    this.tex.colorSpace = THREE.SRGBColorSpace; this.tex.anisotropy = 8;
    this.material = new THREE.MeshStandardMaterial({ map: this.tex, roughness: 0.45, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 });
  }

  /** Four plates for one weight (a 1 m cube). */
  plates() {
    const g = new THREE.Group();
    for (let i = 0; i < 4; i++) {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(0.56, 0.37), this.material);
      m.receiveShadow = true;
      m.rotation.y = (i * Math.PI) / 2;
      m.position.set(Math.sin(m.rotation.y) * 0.4835, 0, Math.cos(m.rotation.y) * 0.4835);
      g.add(m);
    }
    return g;
  }

  write(kg: number) {
    const s = kg < 9.95 ? kg.toFixed(1) : String(Math.round(kg)), now = performance.now();
    if (s === this.text || now - this.when < 120) return;
    this.text = s; this.when = now;
    const x = this.c.getContext('2d')!;
    x.fillStyle = '#b98411'; x.fillRect(0, 0, 256, 170);
    x.strokeStyle = '#17191b'; x.lineWidth = 5; x.strokeRect(9, 9, 238, 152);
    x.fillStyle = '#17191b'; x.textAlign = 'center'; x.textBaseline = 'alphabetic';
    x.font = '700 92px "Bahnschrift", "DIN Alternate", "Arial Narrow", sans-serif'; x.fillText(s, 128, 104);
    x.font = '600 36px "Bahnschrift", "DIN Alternate", "Arial Narrow", sans-serif'; x.fillText('kg', 128, 144);
    this.tex.needsUpdate = true;
  }
}
