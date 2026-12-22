// The splash when a broken cord drops the jumper into the river: thrown spray on ballistic paths and
// foam spreading on the water. For the picture only.
import * as THREE from 'three/webgpu';
import { float, mx_noise_float, positionLocal, smoothstep, uniform, uv, vec3 } from 'three/tsl';

const N = 2600;

export class Splash {
  readonly group = new THREE.Group();
  private readonly drops: THREE.InstancedMesh;
  private readonly foam: THREE.Mesh;
  private readonly age = uniform(0);
  private readonly v: number[][] = [];
  private readonly m = new THREE.Matrix4();
  private readonly dir = new THREE.Vector3();
  private readonly q = new THREE.Quaternion();

  constructor() {
    const mat = new THREE.MeshStandardMaterial({ color: 0xdfeef2, roughness: 0.2, transparent: true, opacity: 0.55, depthWrite: false });
    this.drops = new THREE.InstancedMesh(new THREE.IcosahedronGeometry(1, 0), mat, N);
    this.drops.frustumCulled = false;
    this.group.add(this.drops);
    let s = 7;
    const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
    for (let i = 0; i < N; i++) {
      // a ragged crown leaning outward, and a jet in the middle a moment later; fine spray mostly
      const a = 2 * Math.PI * rnd(), jet = rnd() < 0.35, lobe = 0.75 + 0.25 * Math.sin(5 * a + 1) * Math.sin(3 * a);
      const out = jet ? 0.7 * rnd() : (0.8 + 2.4 * rnd()) * lobe, upw = jet ? 3 + 6 * rnd() : (1.5 + 5.5 * rnd()) * lobe;
      this.v.push([out * Math.cos(a), upw, out * Math.sin(a), 0.004 + 0.022 * rnd() ** 4, (jet ? 0.18 : 0) + 0.10 * rnd(), jet ? 0.1 : 0.35]);
    }
    // foam: a disc of broken white, thick at first, opening into a ring as it spreads and fades
    const fm = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false });
    const p = uv().sub(0.5).mul(2), r = p.length(), t = this.age;
    const n = mx_noise_float(vec3(positionLocal.xy.mul(7), t.mul(0.35))).mul(0.6).add(mx_noise_float(vec3(positionLocal.xy.mul(19), t.mul(0.5))).mul(0.4));
    const rim = smoothstep(1.0, 0.78, r.add(n.mul(0.16))), hole = smoothstep(t.mul(0.55).sub(0.35), t.mul(0.55).add(0.25), r.add(n.mul(0.2)));
    fm.colorNode = vec3(0.80, 0.88, 0.90);
    fm.opacityNode = rim.mul(hole).mul(smoothstep(t.mul(0.22).sub(0.45), t.mul(0.22).add(0.15), n)).mul(float(0.85)).mul(t.mul(-0.45).exp());
    this.foam = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), fm);
    this.foam.rotation.x = -Math.PI / 2; this.foam.position.y = 0.04;
    this.group.add(this.foam);
    this.group.visible = false;
  }

  /** s: time since the body met the water (< 0: none), size ~1 for 75 kg. */
  update(s: number, size: number) {
    this.group.visible = s >= 0 && s < 8;
    if (!this.group.visible) return;
    const k = Math.sqrt(size);
    this.age.value = s;
    this.foam.scale.setScalar(k * (0.6 + 1.7 * Math.sqrt(s) + 0.25 * s));
    this.drops.visible = s < 2.2;
    if (!this.drops.visible) return;
    const up = new THREE.Vector3(0, 1, 0), pos = new THREE.Vector3(), sc = new THREE.Vector3();
    for (let i = 0; i < N; i++) {
      const [vx, vy, vz, r, t0, r0] = this.v[i], t = Math.max(s - t0, 0);
      // spray slows in the air: the finer, the sooner
      const c = 0.012 / r, e = (1 - Math.exp(-c * t)) / c, y = k * vy * e - 4.905 * t * t;
      const vyn = k * vy * Math.exp(-c * t) - 9.81 * t, speed = Math.hypot(k * vx, vyn, k * vz);
      const q = t > 0 && y > -0.05 ? r * k : 0;
      this.dir.set(k * vx, vyn, k * vz).normalize();
      this.q.setFromUnitVectors(up, this.dir);
      pos.set(r0 * vx / 2 + k * vx * e, y, r0 * vz / 2 + k * vz * e);
      sc.set(q, q * (1 + 0.45 * speed), q);           // drawn out along the path
      this.drops.setMatrixAt(i, this.m.compose(pos, this.q, sc));
    }
    this.drops.instanceMatrix.needsUpdate = true;
  }
}
