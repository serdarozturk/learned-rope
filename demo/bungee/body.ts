// The jumper's build follows the weight. One displacement field over the rest pose (T-pose, metres, y
// up, facing +z, 1.80 m tall) widens trunk, arms and legs about their axes; skin, clothes and
// harness take the same field, so everything keeps fitting. It becomes one morph target per mesh
// (0: the modelled 75 kg, 1: 200 kg, slightly below 0: lean), added before the skinning.
import * as THREE from 'three/webgpu';

/** Morph weight for a body weight (kg). Girth grows with the square root of the weight at a fixed
 *  height; the field below is made for sqrt(200 / 75) = 1.63 on average at weight 1. */
export const build = (kg: number) => (Math.sqrt(kg / 75) - 1) / (Math.sqrt(200 / 75) - 1);

const clamp01 = (x: number) => Math.min(Math.max(x, 0), 1);
const smooth = (x: number) => { const t = clamp01(x); return t * t * (3 - 2 * t); };
const up = (v: number, c: number, w: number) => smooth((v - (c - w)) / (2 * w));
/** Smooth curve through (x, y) knots. */
function curve(k: [number, number][], x: number) {
  if (x <= k[0][0]) return k[0][1];
  for (let i = 1; i < k.length; i++) {
    if (x <= k[i][0]) return k[i - 1][1] + (k[i][1] - k[i - 1][1]) * smooth((x - k[i - 1][0]) / (k[i][0] - k[i - 1][0]));
  }
  return k[k.length - 1][1];
}

// growth of the radius at weight 1, by height (trunk, legs) or by distance from the middle (arms)
const SIDE: [number, number][] = [[0.80, 0.55], [0.95, 0.66], [1.09, 0.96], [1.28, 0.62], [1.42, 0.16], [1.50, 0.30], [1.57, 0.10], [1.62, 0]];
const FRONT: [number, number][] = [[0.80, 0.55], [0.92, 1.05], [1.07, 2.05], [1.19, 1.75], [1.33, 0.90], [1.45, 0.25], [1.51, 0.35], [1.57, 0.12], [1.62, 0]];
const BACK: [number, number][] = [[0.80, 0.60], [0.93, 0.80], [1.10, 0.60], [1.30, 0.45], [1.43, 0.25], [1.51, 0.35], [1.57, 0.10], [1.62, 0]];
const LEG: [number, number][] = [[0.24, 0], [0.34, 0.42], [0.50, 0.38], [0.66, 0.60], [0.86, 0.66]];
const ARM: [number, number][] = [[0.17, 0.25], [0.31, 0.72], [0.44, 0.50], [0.54, 0.52], [0.68, 0.18], [0.76, 0.08], [0.88, 0.05]];

/** Displacement of rest point (x, y, z) at weight 1. */
function field(x: number, y: number, z: number, out: THREE.Vector3) {
  const ax = Math.abs(x), s = x < 0 ? -1 : 1;
  // the same shares as the skin weights (art/bungee/jumper.py)
  const arm = up(ax, 0.165 + 0.35 * Math.min(Math.max(1.40 - y, 0), 0.2), 0.050) * up(y, 1.24, 0.06);
  const leg = up(0.955 - y - 0.25 * (0.09 - Math.min(ax, 0.09)), 0.02, 0.06);
  const trunk = (1 - arm) * (1 - leg);
  // Every part grows outward by a share of its nominal radius, not of the point's own: scaling the
  // points themselves also blew up the folds of the cloth (a quilted look).
  const flat = (a: number, b: number) => 1 / Math.max(Math.hypot(a, b), 0.6);
  // trunk: sides, belly and back apart (eased over the side seam)
  const f = up(z, 0, 0.06), gz = curve(FRONT, y) * f + curve(BACK, y) * (1 - f);
  const belly = Math.exp(-(((y - 1.06) / 0.10) ** 2)) * f * smooth(z / 0.12);
  const kt = trunk * flat(x / 0.165, z / 0.118);
  out.set(kt * x * curve(SIDE, y), -trunk * 0.05 * belly, kt * z * gz);
  // arms: about the line shoulder - elbow - wrist; the underside hangs a little
  const ga = curve(ARM, ax), dy = y - 1.408, dz = z + 0.022;
  const ka = arm * ga * flat(dy / 0.052, dz / 0.052), low = 1 - up(dy, 0, 0.03);
  out.y += ka * dy * (0.65 + 0.8 * low); out.z += ka * dz;
  // legs: about hip - knee - ankle, the thighs pushed apart, never across the middle
  const cx = s * curve([[0.092, 0.112], [0.50, 0.105], [0.915, 0.092]], y), gl = curve(LEG, y), dx = x - cx;
  const kl = gl * flat(dx / 0.078, z / 0.078);
  let lx = dx * kl + s * 0.05 * gl;
  if (s * (x + lx) < 0.004) lx = Math.min(0, s * 0.004 - x) * s >= 0 ? 0 : s * 0.004 - x;
  out.x += leg * lx; out.z += leg * z * kl;
  return out;
}

/** Adds the build as a morph target; the mesh's rest vertices are in the model's space through M. */
export function addBuild(mesh: THREE.Mesh, M: THREE.Matrix4) {
  const g = mesh.geometry, P = g.attributes.position, N = g.attributes.normal, n = P.count;
  const inv = M.clone().invert(), nm = new THREE.Matrix3().getNormalMatrix(M), nmi = new THREE.Matrix3().getNormalMatrix(inv);
  const dp = new Float32Array(3 * n), dn = new Float32Array(3 * n);
  const p = new THREE.Vector3(), q = new THREE.Vector3(), d = new THREE.Vector3(), nn = new THREE.Vector3(), J = new THREE.Matrix3();
  const c = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()], h = 0.004;
  for (let i = 0; i < n; i++) {
    p.fromBufferAttribute(P, i).applyMatrix4(M);
    field(p.x, p.y, p.z, d);
    q.copy(p).add(d).applyMatrix4(inv);
    dp[3 * i] = q.x - P.getX(i); dp[3 * i + 1] = q.y - P.getY(i); dp[3 * i + 2] = q.z - P.getZ(i);
    // normal: inverse transpose of the field's gradient (central differences)
    for (let a = 0; a < 3; a++) {
      const e = [0, 0, 0]; e[a] = h;
      field(p.x + e[0], p.y + e[1], p.z + e[2], c[a]);
      field(p.x - e[0], p.y - e[1], p.z - e[2], q);
      c[a].sub(q).divideScalar(2 * h); c[a].setComponent(a, c[a].getComponent(a) + 1);
    }
    J.set(c[0].x, c[1].x, c[2].x, c[0].y, c[1].y, c[2].y, c[0].z, c[1].z, c[2].z);
    nn.fromBufferAttribute(N, i).applyMatrix3(nm).normalize();
    if (J.determinant() > 0.05) nn.applyMatrix3(J.invert().transpose()).normalize();
    nn.applyMatrix3(nmi).normalize();
    dn[3 * i] = nn.x - N.getX(i); dn[3 * i + 1] = nn.y - N.getY(i); dn[3 * i + 2] = nn.z - N.getZ(i);
  }
  g.morphAttributes.position = [new THREE.BufferAttribute(dp, 3)];
  g.morphAttributes.normal = [new THREE.BufferAttribute(dn, 3)];
  g.morphTargetsRelative = true;
  mesh.updateMorphTargets();
}

/** The camera stick in the right fist, rest pose: a point on its axis and its direction (out past the
 *  thumb, 20 degrees across the palm). */
export const FIST = { at: new THREE.Vector3(-0.815, 1.373, -0.015), dir: new THREE.Vector3(-Math.sin(0.35), 0, Math.cos(0.35)) };

/** Second morph target of the gloves: the right fingers closed round the stick, the thumb along it. */
export function addGrip(mesh: THREE.Mesh, M: THREE.Matrix4) {
  const g = mesh.geometry, P = g.attributes.position, N = g.attributes.normal, n = P.count, inv = M.clone().invert();
  const dp = new Float32Array(3 * n), dn = new Float32Array(3 * n), p = new THREE.Vector3(), q = new THREE.Vector3(), nn = new THREE.Vector3();
  const { at, dir } = FIST, e = new THREE.Vector3(-dir.z, 0, dir.x), Y = new THREE.Vector3(0, 1, 0);   // e: towards the fingertips
  const r = 0.025;                                         // stick and half a finger
  const nm = new THREE.Matrix3().getNormalMatrix(M), nmi = new THREE.Matrix3().getNormalMatrix(inv);
  for (let i = 0; i < n; i++) {
    p.fromBufferAttribute(P, i).applyMatrix4(M);
    if (p.x > -0.70) continue;
    q.copy(p).sub(at);
    const s = q.dot(e), up = q.y, along = q.dot(dir);
    nn.fromBufferAttribute(N, i).applyMatrix3(nm).normalize();
    if (p.z > 0.040) q.copy(p).addScaledVector(Y, 0.012 * smooth((p.z - 0.040) / 0.02));
    else if (s > 0) {
      const a = s / r;                                     // rolled up on a circle round the stick
      q.copy(at).addScaledVector(dir, along).addScaledVector(e, up * Math.sin(a)).addScaledVector(Y, up * Math.cos(a));
      const ne = nn.dot(e), nu = nn.y, nd = nn.dot(dir);
      nn.set(0, 0, 0).addScaledVector(dir, nd).addScaledVector(e, ne * Math.cos(a) + nu * Math.sin(a)).addScaledVector(Y, nu * Math.cos(a) - ne * Math.sin(a));
    } else continue;
    q.applyMatrix4(inv); nn.applyMatrix3(nmi).normalize();
    dp.set([q.x - P.getX(i), q.y - P.getY(i), q.z - P.getZ(i)], 3 * i);
    dn.set([nn.x - N.getX(i), nn.y - N.getY(i), nn.z - N.getZ(i)], 3 * i);
  }
  g.morphAttributes.position!.push(new THREE.BufferAttribute(dp, 3));
  g.morphAttributes.normal!.push(new THREE.BufferAttribute(dn, 3));
  mesh.updateMorphTargets();
}
