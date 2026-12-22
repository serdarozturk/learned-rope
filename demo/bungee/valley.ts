// The bungee scene's surroundings, made in Blender (art/bungee/): the canyon with its path-traced
// light baked into the ground texture, the river, conifers (meshes near the jump, sprites beyond),
// the bridge, and the sky. Colours in the baked images are radiance x scale.
import * as THREE from 'three/webgpu';
import {
  abs, attribute, cameraPosition, fwidth, hash, instanceIndex, length, clamp, color, dot, exp, float, max, mix, mx_noise_float, normalize, positionWorld, pow, reflect,
  reflector, smoothstep, texture, time, uv, vec2, vec3, varying, normalWorld, modelWorldMatrix, vec4,
} from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const DIR = import.meta.env.BASE_URL + 'bungee/';
const NEAR_TREES = 85;                                  // m from the jump: trees drawn as meshes
export const SUN = { color: new THREE.Color(1.0, 0.91, 0.78), intensity: 7.5 };   // as in Blender (W/m2)

interface Arr { type: 'uint16' | 'uint32' | 'float32'; offset: number; count: number; item: number; min?: number[]; size?: number[] }
interface ValleyInfo {
  scale: number; sunDir: number[]; treeHeight: number; spriteViews: number; spriteWidth: number; spriteHeight: number;
  arrays: Record<string, Arr>;
}

const loadTexture = async (name: string, srgb = true) => {
  const t = await new THREE.TextureLoader().loadAsync(DIR + name);
  t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  t.anisotropy = 8;
  return t;
};

/** Tiling grey noise, mean 0.5: relief finer than the baked texture's 10 cm texels. */
function detailTexture() {
  const S = 256, d = new Uint8Array(4 * S * S), g = new Float32Array(S * S);
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (const [cells, amp] of [[8, 0.5], [16, 0.6], [32, 0.7], [64, 0.7], [128, 0.5]]) {
    const v = Float32Array.from({ length: cells * cells }, () => 2 * Math.PI * rnd());    // gradient directions
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      const fx = (x / S) * cells, fy = (y / S) * cells, ix = Math.floor(fx), iy = Math.floor(fy);
      const s = (t: number) => t * t * (3 - 2 * t), ux = s(fx - ix), uy = s(fy - iy);
      const at = (a: number, b: number) => {
        const q = v[(b % cells) * cells + (a % cells)];
        return Math.cos(q) * (fx - a) + Math.sin(q) * (fy - b);
      };
      g[y * S + x] += amp * ((at(ix, iy) * (1 - ux) + at(ix + 1, iy) * ux) * (1 - uy) + (at(ix, iy + 1) * (1 - ux) + at(ix + 1, iy + 1) * ux) * uy);
    }
  }
  for (let i = 0; i < S * S; i++) {
    d[4 * i] = d[4 * i + 1] = d[4 * i + 2] = Math.max(0, Math.min(255, 127.5 + 170 * g[i])); d[4 * i + 3] = 255;
  }
  const t = new THREE.DataTexture(d, S, S);
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.generateMipmaps = true;
  t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter; t.anisotropy = 8; t.needsUpdate = true;
  return t;
}

export interface Valley { group: THREE.Group; sky: THREE.Texture; env: THREE.Texture; scale: number; sunDir: THREE.Vector3; bridge: THREE.Object3D }

export async function loadValley(): Promise<Valley> {
  const [info, bin, ground, waterlight, trees, needles, sky, env, bridge] = await Promise.all([
    fetch(DIR + 'valley.json').then((r) => r.json() as Promise<ValleyInfo>),
    fetch(DIR + 'valley.bin').then((r) => r.arrayBuffer()),
    loadTexture('ground.webp'), loadTexture('waterlight.webp'), loadTexture('trees.webp'), loadTexture('needles.webp'),
    loadTexture('sky.webp'), loadTexture('env.webp'), new GLTFLoader().loadAsync(DIR + 'bridge.glb'),
  ]);
  const raw = (n: string) => {
    const a = info.arrays[n];
    const T = { uint16: Uint16Array, uint32: Uint32Array, float32: Float32Array }[a.type];
    return new T(bin, a.offset, a.count);
  };
  const positions = (n: string) => {       // 16-bit positions over their box
    const a = info.arrays[n], q = raw(n), p = new Float32Array(a.count);
    if (!a.size || !a.min) return q as Float32Array;
    for (let i = 0; i < a.count; i++) p[i] = a.min[i % 3] + (q[i] / 65535) * a.size[i % 3];
    return p;
  };
  const group = new THREE.Group();
  const sunDir = new THREE.Vector3().fromArray(info.sunDir).normalize();
  const inv = 1 / info.scale;

  // --- ground
  {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(positions('terrainPos'), 3));
    g.setAttribute('uv', new THREE.BufferAttribute(raw('terrainUv'), 2, true));
    g.setIndex(new THREE.BufferAttribute(raw('terrainIdx'), 1));
    const det = detailTexture();
    const m = new THREE.MeshBasicNodeMaterial();
    // projected from the side and from above, on turned axes so that no two layers line up
    g.computeVertexNormals();
    const p = positionWorld, n = abs(normalize(attribute<'vec3'>('normal', 'vec3')));
    const flat = smoothstep(0.55, 0.85, n.y), xSide = smoothstep(0.35, 0.65, n.x.div(n.x.add(n.z).add(1e-3)));
    const layer = (a: number, s: number) => {
      const turn = (u: THREE.Node<'float'>, w: THREE.Node<'float'>) =>
        texture(det, vec2(u.mul(Math.cos(a)).add(w.mul(Math.sin(a))), w.mul(Math.cos(a)).sub(u.mul(Math.sin(a)))).mul(s)).r;
      return mix(mix(turn(p.x, p.y), turn(p.z, p.y), xSide), turn(p.x, p.z), flat).sub(0.5);
    };
    const d = layer(0.6, 0.11).add(layer(-0.9, 0.37));
    m.colorNode = texture(ground).rgb.mul(inv).mul(d.mul(0.85).add(1));
    const mesh = new THREE.Mesh(g, m);
    mesh.name = 'ground';
    group.add(mesh);
  }

  // --- trees: x, y, z, scale, turn, sun, sky
  {
    const t = raw('trees') as Float32Array, n = t.length / 7;
    const near: number[] = [], far: number[] = [];
    for (let i = 0; i < n; i++) (Math.hypot(t[7 * i] - 5, t[7 * i + 2]) < NEAR_TREES ? near : far).push(i);
    const M = new THREE.Matrix4(), Q = new THREE.Quaternion(), Y = new THREE.Vector3(0, 1, 0), P = new THREE.Vector3(), S = new THREE.Vector3();
    const light = (ids: number[]) => new THREE.InstancedBufferAttribute(Float32Array.from(ids.flatMap((i) => [t[7 * i + 5], t[7 * i + 6]])), 2);
    // meshes near the jump, lit here: sun through the crown (wrapped), sky from above
    const crown = new THREE.BufferGeometry();
    crown.setAttribute('position', new THREE.BufferAttribute(positions('needlesPos'), 3));
    crown.setAttribute('normal', new THREE.BufferAttribute(raw('needlesNrm'), 3));
    crown.setAttribute('uv', new THREE.BufferAttribute(raw('needlesUv'), 2));
    crown.setAttribute('ao', new THREE.BufferAttribute(raw('needlesAo'), 1));
    crown.setIndex(new THREE.BufferAttribute(raw('needlesIdx'), 1));
    crown.setAttribute('treeLight', light(near));
    const trunk = new THREE.BufferGeometry();
    trunk.setAttribute('position', new THREE.BufferAttribute(positions('trunkPos'), 3));
    trunk.setIndex(new THREE.BufferAttribute(raw('trunkIdx'), 1));
    trunk.setAttribute('treeLight', light(near));
    const sunE = vec3(SUN.color.r, SUN.color.g, SUN.color.b).mul(SUN.intensity / Math.PI), skyE = vec3(0.34, 0.52, 0.84);
    const vis = attribute<'vec2'>('treeLight', 'vec2');
    const shade = (ao: THREE.Node<'float'>, k: THREE.Node<'float'>) => sunE.mul(vis.x).mul(k).add(skyE.mul(vis.y).mul(ao));
    const cm = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide });
    const map = texture(needles);
    const ndl = clamp(dot(normalize(attribute<'vec3'>('normal', 'vec3')), vec3(0, 1, 0)).mul(0.25).add(0.35), 0, 1);
    // the instances turn about y only: the sun's height is the same for all, its side comes from the
    // normal in world space
    const nw = varying(modelWorldMatrix.mul(vec4(normalWorld, 0)).xyz);
    const lit = clamp(dot(normalize(nw), vec3(sunDir.x, sunDir.y, sunDir.z)).mul(0.62).add(0.38), 0, 1);
    const ao = attribute<'float'>('ao', 'float');
    // each tree its own green; the level meets the path-traced sprites (a crown mostly shades itself)
    const tint = mix(vec3(0.82, 0.94, 0.80), vec3(1.16, 1.06, 0.72), hash(instanceIndex));
    cm.colorNode = map.rgb.mul(shade(ao.mul(ndl.add(0.4)), lit.mul(ao))).mul(tint).mul(0.42);
    cm.opacityNode = map.a; cm.alphaTest = 0.38;
    const tm = new THREE.MeshBasicNodeMaterial();
    tm.colorNode = vec3(0.09, 0.062, 0.042).mul(shade(float(0.45), float(0.3)));
    const crowns = new THREE.InstancedMesh(crown, cm, near.length), trunks = new THREE.InstancedMesh(trunk, tm, near.length);
    near.forEach((i, k) => {
      const s = t[7 * i + 3];
      M.compose(P.set(t[7 * i], t[7 * i + 1], t[7 * i + 2]), Q.setFromAxisAngle(Y, t[7 * i + 4]), S.set(s, s, s));
      crowns.setMatrixAt(k, M); trunks.setMatrixAt(k, M);
    });
    // sprites beyond: the view of the atlas seen from the jump, turned towards it
    const w = info.spriteWidth, h = info.spriteHeight;
    const quad = new THREE.PlaneGeometry(w, h); quad.translate(0, 5.6, 0);
    const cell = new Float32Array(far.length);
    quad.setAttribute('treeLight', light(far));
    quad.setAttribute('cell', new THREE.InstancedBufferAttribute(cell, 1));
    const sm = new THREE.MeshBasicNodeMaterial();
    const at = texture(trees, vec2(uv().x.add(attribute<'float'>('cell', 'float')).div(info.spriteViews), uv().y));
    // the sprite has full sun and sky in it; in the shade only the (bluer) sky part is left
    sm.colorNode = at.rgb.mul(inv).mul(tint).mul(1.8).mul(mix(vec3(0.20, 0.27, 0.38), vec3(1), vis.x)).mul(vis.y.mul(0.8).add(0.2));
    sm.opacityNode = at.a; sm.alphaTest = 0.32;
    const sprites = new THREE.InstancedMesh(quad, sm, far.length);
    far.forEach((i, k) => {
      const dx = 5 - t[7 * i], dz = -t[7 * i + 2], s = t[7 * i + 3];
      M.compose(P.set(t[7 * i], t[7 * i + 1], t[7 * i + 2]), Q.setFromAxisAngle(Y, Math.atan2(dx, dz)), S.set(s, s, s));
      sprites.setMatrixAt(k, M);
      const a = Math.atan2(-dz, dx) / (2 * Math.PI);            // Blender's y is -z
      cell[k] = ((Math.round(a * info.spriteViews) % info.spriteViews) + info.spriteViews) % info.spriteViews;
    });
    for (const q of [crowns, trunks, sprites]) { q.frustumCulled = false; group.add(q); }
  }

  // --- river: planar reflection (half size), ripples, the light that reaches the water
  {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(positions('riverPos'), 3));
    g.setAttribute('uv', new THREE.BufferAttribute(raw('riverM'), 2));
    g.setIndex(new THREE.BufferAttribute(raw('riverIdx'), 1));
    const rm = raw('riverM') as Float32Array;
    let smax = 0;
    for (let i = 0; i < rm.length; i += 2) smax = Math.max(smax, rm[i]);
    const m = new THREE.MeshBasicNodeMaterial();
    const q = uv();                                              // metres along and across
    const flow = q.sub(vec2(time.mul(1.1), 0));
    // surface slope: two layers of moving noise, finite differences
    const H = (p: THREE.Node<'vec2'>) => mx_noise_float(vec3(p.mul(vec2(0.42, 0.62)), time.mul(0.35)))
      .add(mx_noise_float(vec3(p.mul(vec2(1.3, 1.7)).add(9), time.mul(0.6))).mul(0.45));
    const h0 = H(flow), e = 0.12;
    const sx = H(flow.add(vec2(e, 0))).sub(h0).div(e), sz = H(flow.add(vec2(0, e))).sub(h0).div(e);
    const calm = exp(abs(q.y).div(-16)).mul(0.5).add(0.5);
    // ripples smaller than a pixel would sparkle: they fade out with the pixel's size on the water
    const px = length(fwidth(q));
    const slope = vec2(sx, sz).mul(0.060).mul(calm).mul(float(1).sub(smoothstep(0.12, 0.9, px).mul(0.9)));
    const N = normalize(vec3(slope.x.negate(), 1, slope.y));
    const V = normalize(cameraPosition.sub(positionWorld));
    const fres = pow(float(1).sub(clamp(dot(N, V), 0, 1)), 5).mul(0.97).add(0.022);
    const mirror = reflector({ resolutionScale: 0.5, generateMipmaps: false, bounces: false });
    mirror.target.rotateX(-Math.PI / 2);
    group.add(mirror.target);
    mirror.uvNode = mirror.uvNode!.add(vec2(slope.x, slope.y).mul(0.35));
    const lit = texture(waterlight, vec2(q.x.div(smax), q.y.div(54).add(0.5))).rgb.mul(4);
    // colour of the water body: green-blue, paler over the gravel at the banks
    const shore = smoothstep(0.55, 1.0, abs(q.y).add(h0.mul(1.2)).div(22));
    const body = mix(vec3(0.010, 0.062, 0.066), vec3(0.075, 0.120, 0.085), shore);
    const R = reflect(V.negate(), N);
    const glint = pow(max(dot(R, vec3(sunDir.x, sunDir.y, sunDir.z)), 0), 420).mul(26).mul(smoothstep(0.35, 0.8, lit.r));
    m.colorNode = body.mul(lit).mul(float(1).sub(fres)).add(mirror.rgb.mul(fres)).add(color(SUN.color).mul(glint));
    const river = new THREE.Mesh(g, m);
    river.name = 'river';
    group.add(river);
  }

  // --- bridge
  bridge.scene.traverse((o) => {
    const q = o as THREE.Mesh;
    if (q.isMesh) q.castShadow = q.receiveShadow = true;
  });
  group.add(bridge.scene);

  sky.mapping = env.mapping = THREE.EquirectangularReflectionMapping;
  return { group, sky, env, scale: info.scale, sunDir, bridge: bridge.scene };
}
