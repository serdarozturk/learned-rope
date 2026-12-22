// The bungee jumper: a skinned figure (art/bungee/jumper.py) that shows the simulated body
// (ragdoll.ts, computed in the worker with the cord). Nothing is animated by hand here.
import * as THREE from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { BUNGEE } from '../rope/bungeeShape';
import { addBuild, build } from './body';
import { PARTS } from './ragdoll';

const PELVIS = new THREE.Vector3(0, 0.985, -0.005);      // centre of the pelvis part in the model
const CUFF = new THREE.Vector3(0, 0.150, -0.022);        // on the shin's axis, beside the foot bone
const X = new THREE.Vector3(1, 0, 0), Y = new THREE.Vector3(0, 1, 0);
const clamp01 = (x: number) => Math.min(Math.max(x, 0), 1);
const ease = (x: number) => { const t = clamp01(x); return t * t * (3 - 2 * t); };
interface Rig { b: THREE.Bone; rest: THREE.Quaternion; part: number }

export class Jumper {
  readonly group = new THREE.Group();
  private readonly model: THREE.Object3D;
  private readonly bones: Rig[] = [];                    // parents before children
  private readonly named: Record<string, Rig> = {};
  private readonly turned = PARTS.map(() => new THREE.Quaternion());
  private readonly slings: THREE.Mesh[] = [];
  private readonly ring: THREE.Mesh;
  load = 0;                                              // smoothed cord force / weight
  private readonly meshes: THREE.Mesh[] = [];
  readonly head = new THREE.Vector3();
  readonly com = new THREE.Vector3();
  readonly eye = { pos: new THREE.Vector3(), dir: new THREE.Vector3(), up: new THREE.Vector3() };

  static async load() {
    const g = await new GLTFLoader().loadAsync(import.meta.env.BASE_URL + 'bungee/jumper.glb');
    return new Jumper(g.scene);
  }

  private constructor(model: THREE.Object3D) {
    this.model = model;
    this.group.add(model);
    model.updateMatrixWorld(true);
    model.traverse((o) => {
      const b = o as THREE.Bone, m = o as THREE.Mesh;
      if (b.isBone) {
        const name = b.name.replace('.', '');
        const at = PARTS.indexOf((name === 'neck' ? 'head' : name.replace('foot', 'shin')) as (typeof PARTS)[number]);
        const e = { b, rest: b.getWorldQuaternion(new THREE.Quaternion()), part: at };
        this.bones.push(e); this.named[name] = e;
      }
      if (m.isMesh) { m.castShadow = m.receiveShadow = true; m.frustumCulled = false; this.meshes.push(m); }
    });
    for (const m of this.meshes) addBuild(m, m.matrixWorld);
    const web = new THREE.MeshStandardMaterial({ color: 0xb98a10, roughness: 0.6 });
    for (let i = 0; i < 2; i++) {
      const s = new THREE.Mesh(new THREE.BoxGeometry(0.030, 1, 0.007), web);
      s.castShadow = true;
      this.slings.push(s); this.group.add(s);
    }
    this.ring = new THREE.Mesh(new THREE.TorusGeometry(0.034, 0.0075, 12, 28), new THREE.MeshStandardMaterial({ color: 0xb9bec4, metalness: 1, roughness: 0.25 }));
    this.ring.castShadow = true;
    this.group.add(this.ring);
  }

  /** The figure's build for a body weight (body.ts). */
  setWeight(kg: number) {
    for (const m of this.meshes) if (m.morphTargetInfluences) m.morphTargetInfluences[0] = build(kg);
  }

  /** Helmet camera: the head itself is not drawn. */
  helmetCam(on: boolean) {
    for (const m of this.meshes) if (/helmet|lens|frame/i.test(m.name)) m.visible = !on;
  }

  /** One frame. ring: the cord's end; body: jump.body (frames.ts); load: cord force over the weight;
   *  t: s since the push-off started; dt: simulated time. */
  update(ring: THREE.Vector3, body: Float64Array, load: number, t: number, dt: number) {
    this.load += (load - this.load) * (1 - Math.exp(-dt / 0.12));
    const { turned, model, named } = this, q = new THREE.Quaternion(), p = new THREE.Quaternion();
    turned.forEach((r, i) => r.fromArray(body, 6 + 4 * i).normalize());
    this.com.fromArray(body, 3);
    model.quaternion.identity(); model.position.set(0, 0, 0);
    // every bone takes its part's turn; neck and feet lie between or beside the simulated parts
    const world = new Map<THREE.Object3D, THREE.Quaternion>();
    const point = 0.75 * ease((t - 0.2) / 0.4);            // toes stretched once off the platform
    model.updateMatrixWorld(true);
    for (const { b, rest, part } of this.bones) {
      const r = q.copy(turned[part]);
      if (b === named.neck.b) r.slerp(turned[2], 0.5);
      if (b === named.footL.b || b === named.footR.b) {
        // flat on the platform (the heel comes up as the body leans out), then stretched
        const f = new THREE.Vector3(0, -1, 0).applyQuaternion(r), flat = t < BUNGEE.push ? Math.atan2(Math.hypot(f.x, f.z), -f.y) * Math.sign(f.x) * (1 - ease(t / BUNGEE.push)) : 0;
        r.multiply(p.setFromAxisAngle(X, point + flat));
      }
      const w = r.clone().multiply(rest), up = world.get(b.parent!) ?? b.parent!.getWorldQuaternion(new THREE.Quaternion());
      world.set(b, w);
      b.quaternion.copy(up).invert().multiply(w);
    }
    // the pelvis bone where the pelvis part is
    model.updateMatrixWorld(true);
    const at = named.pelvis.b.getWorldPosition(new THREE.Vector3());
    const want = new THREE.Vector3(0, 0.95, -0.005).sub(PELVIS).applyQuaternion(turned[0]).add(new THREE.Vector3().fromArray(body, 0));
    model.position.copy(want.sub(at));
    model.updateMatrixWorld(true);

    // --- slings and ring
    const ends = [named.footL, named.footR].map(({ b, part }) => b.getWorldPosition(new THREE.Vector3()).add(CUFF.clone().setY(0.058).setZ(0).applyQuaternion(turned[part])));
    const mid = ends[0].clone().add(ends[1]).multiplyScalar(0.5).sub(ring).normalize();
    this.ring.position.copy(ring);
    this.ring.quaternion.setFromUnitVectors(X, mid);
    ends.forEach((a, i) => {
      const d = a.clone().sub(ring), l = d.length(), s = this.slings[i];
      s.position.copy(ring).addScaledVector(d, 0.5);
      s.scale.y = l;
      s.quaternion.setFromUnitVectors(Y, d.divideScalar(l));
    });
    named.head.b.getWorldPosition(this.head);
    const face = turned[3];
    this.eye.dir.set(0, 0, 1).applyQuaternion(face);
    this.eye.up.set(0, 1, 0).applyQuaternion(face);
    this.eye.pos.copy(this.head).addScaledVector(this.eye.up, 0.16).addScaledVector(this.eye.dir, 0.10);
  }
}
