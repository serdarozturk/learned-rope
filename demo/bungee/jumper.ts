// The bungee jumper: a skinned figure (art/bungee/jumper.py) posed from the simulation. The
// simulated cord carries a point mass at its end; the figure's attitude is a rigid body hung at the
// ankles: the cord's force there turns it about its centre of mass. The limbs follow the load: arms
// spread in free fall, drawn towards the head while the cord pulls. The attitude and the pose are
// for the picture only and do not act back on the cord.
import * as THREE from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { BUNGEE } from '../rope/bungeeShape';
import { addBuild, build } from './body';

const ANKLES = new THREE.Vector3(0, 0.150, -0.020);      // middle between the cuffs, in the model
const SLING = 0.24;                                      // m from the cuffs to the cord's ring
const GYR2 = 0.42 ** 2;                                  // m2, radius of gyration, arms spread
const ARM = BUNGEE.com;

const Y = new THREE.Vector3(0, 1, 0);
// model axes when floating: head along +x, face up
const FLOAT = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(new THREE.Vector3(0, 0, 1), new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0)));
const clamp01 = (x: number) => Math.min(Math.max(x, 0), 1);
const ease = (x: number) => { const t = clamp01(x); return t * t * (3 - 2 * t); };

export class Jumper {
  readonly group = new THREE.Group();
  private readonly model: THREE.Object3D;
  private readonly bones: Record<string, { b: THREE.Bone; q0: THREE.Quaternion; pr: THREE.Quaternion }> = {};
  private readonly slings: THREE.Mesh[] = [];
  private readonly ring: THREE.Mesh;
  private readonly omega = new THREE.Vector3();          // rad/s, world
  private readonly q = new THREE.Quaternion();           // attitude, model to world
  private readonly q0 = new THREE.Quaternion().setFromAxisAngle(Y, Math.PI / 2);   // faces +x
  private readonly toCuffs = new THREE.Vector3();        // unit, ring to cuffs
  load = 0;                                              // smoothed cord force / weight
  private readonly meshes: THREE.Mesh[] = [];
  private reach = 0;                                     // 0..1: arms held out ahead (helmet camera)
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
        this.bones[b.name.replace('.', '')] = { b, q0: b.quaternion.clone(), pr: b.parent!.getWorldQuaternion(new THREE.Quaternion()) };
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
    this.reset();
  }

  reset() {
    this.omega.set(0, 0, 0);
    this.q.copy(this.q0);
    this.load = 0;
  }

  /** The figure's build for a body weight (body.ts). */
  setWeight(kg: number) {
    for (const m of this.meshes) if (m.morphTargetInfluences) m.morphTargetInfluences[0] = build(kg);
  }

  /** Helmet camera: arms held out ahead, into its picture; the head itself is not drawn. */
  helmetCam(on: boolean, dt: number) {
    this.reach += ((on ? 1 : 0) - this.reach) * (on && dt === 0 ? 1 : 1 - Math.exp(-dt / 0.25));
    if (!on) this.reach = 0;
    for (const m of this.meshes) if (/helmet|lens|frame/i.test(m.name)) m.visible = !on;
  }

  /** Turns a bone by `ang` about a model-space axis (its rest frame carried by its parents). */
  private turn(name: string, ...rot: [THREE.Vector3, number][]) {
    const e = this.bones[name];
    if (!e) return;
    const R = new THREE.Quaternion(), S = new THREE.Quaternion();
    for (const [ax, ang] of rot) R.premultiply(S.setFromAxisAngle(ax, ang));
    e.b.quaternion.copy(e.pr).invert().multiply(R).multiply(e.pr).multiply(e.q0);
  }

  /** One frame. ring: the cord's end; pull: unit vector from it along the cord; force: cord force on
   *  the jumper (N); t: s since the push-off started (< 0: standing); dt: simulated time. */
  update(ring: THREE.Vector3, pull: THREE.Vector3, force: number, kg: number, t: number, dt: number, wet = -1) {
    const g = 9.81, up = new THREE.Vector3();
    const push = BUNGEE.push;
    this.load += (force / (kg * g) - this.load) * (1 - Math.exp(-dt / 0.12));
    if (t < push) {
      // on the platform: lean into the leap, turning about the feet
      const lean = 0.03 + 0.62 * Math.max(t / push, 0) ** 2 + 0.012 * Math.sin(t * 2.1);
      this.q.setFromAxisAngle(new THREE.Vector3(0, 0, -1), lean).multiply(this.q0);
      this.omega.set(0, 0, -1.25);
    } else {
      const n = Math.max(1, Math.ceil(dt / 0.002)), h = dt / n;
      const lever = new THREE.Vector3(), tq = new THREE.Vector3(), dq = new THREE.Quaternion();
      for (let i = 0; i < n; i++) {
        up.copy(Y).applyQuaternion(this.q);
        // moment of the cord force about the centre of mass, over m k^2; air and body damping
        lever.copy(up).multiplyScalar(-ARM);
        tq.copy(lever).cross(pull).multiplyScalar(force / (kg * GYR2));
        this.omega.addScaledVector(tq, h).multiplyScalar(Math.exp(-h * (0.12 + 1.5 * Math.min(this.load, 1.5))));
        if (wet >= 0) {
          // in the river: turned onto the back, face up, the feet towards the cord's end
          this.omega.multiplyScalar(Math.exp(-h / 0.25));
          this.q.slerp(FLOAT, 1 - Math.exp(-h * Math.min(1.6 * Math.max(t - wet - 0.3, 0), 1.6)));
        }
        const w = this.omega.length();
        if (w > 1e-6) this.q.premultiply(dq.setFromAxisAngle(tq.copy(this.omega).divideScalar(w), w * h));
      }
      this.q.normalize();
    }
    up.copy(Y).applyQuaternion(this.q);
    // the sling lies over the edge at first, then lines up with the legs
    const stand = new THREE.Vector3(-0.20, 0.135, 0).normalize();
    this.toCuffs.copy(stand).lerp(up, ease((t - 0.1) / (push + 0.25))).normalize();
    const cuffs = this.toCuffs.clone().multiplyScalar(SLING).add(ring);
    this.model.quaternion.copy(this.q);
    this.model.position.copy(ANKLES).applyQuaternion(this.q).negate().add(cuffs);

    // --- pose (model space: x to the left hand, y up, z forward)
    const X = new THREE.Vector3(1, 0, 0), Z = new THREE.Vector3(0, 0, 1);
    const crouch = t < push ? ease((t + 0.45) / 0.45) * (1 - ease((t - 0.08) / (push - 0.08))) : 0;
    const air = ease((t - 0.15) / 0.5), pull01 = clamp01(this.load / 1.4) * air;
    const sway = Math.sin(t * 1.7) * 0.05 + Math.sin(t * 2.9 + 1) * 0.03;
    // arms: spread in the air; the load draws them towards the head
    const free = clamp01(1 - this.load / 0.8);
    for (const [s, sd] of [[1, 'L'], [-1, 'R']] as const) {
      const wave = sway + 0.04 * Math.sin(t * 5.3 + s) * free * air;
      const lift = (t < 0 ? 0.05 : 0.12 * air) + 1.10 * pull01 + wave;      // about z: up, to the head
      const back = (-0.20 * free * air + 0.32 * pull01) + 0.35 * crouch;    // about y: forward +
      const r = this.reach, mix = (a: number, b: number) => a + (b - a) * r;
      this.turn(`upperarm${sd}`, [Y, -s * mix(back, 1.36 + 0.5 * wave)], [Z, s * mix(lift, 0.10)], [X, -r * (0.10 + 1.0 * air - 0.30 * pull01 + wave)]);
      this.turn(`forearm${sd}`, [Y, -s * mix(0.16 + 0.10 * free * air + 0.22 * pull01, 0.1)]);
      this.turn(`hand${sd}`, [Z, s * (0.05 + 0.15 * pull01)], [Y, -s * 0.05]);
      // legs: together in the cuffs, bent for the push, almost straight in the air
      const kneel = 0.75 * crouch + 0.10 * free * air + 0.05;
      const trail = 0.10 * free * air;
      this.turn(`thigh${sd}`, [X, -0.85 * kneel + trail], [Z, -s * 0.045]);
      this.turn(`shin${sd}`, [X, 1.55 * kneel]);
      this.turn(`foot${sd}`, [X, -0.70 * kneel + 0.75 * air]);
    }
    const arch = -0.10 * free * air + 0.10 * pull01 + 0.30 * crouch;
    this.turn('spine', [X, 0.5 * arch], [Z, 0.4 * sway]);
    this.turn('chest', [X, 0.5 * arch]);
    this.turn('neck', [X, -0.16 * free * air + 0.12 * pull01]);
    this.turn('head', [X, (t < 0 ? 0.22 + 0.10 * Math.sin(t * 0.9) : 0.18 * (1 - air)) - 0.30 * free * air + 0.12 * pull01], [Y, 0.10 * Math.sin(t * 0.8)]);
    // the cuffs hold the ankles together at the sling: put them back there after the leg pose
    this.model.updateMatrixWorld(true);
    const aL = this.bones.footL.b.getWorldPosition(new THREE.Vector3()), aR = this.bones.footR.b.getWorldPosition(new THREE.Vector3());
    const mid = aL.clone().add(aR).multiplyScalar(0.5).addScaledVector(up, 0.058);
    this.model.position.add(cuffs).sub(mid);
    this.model.updateMatrixWorld(true);

    // --- slings and ring
    this.ring.position.copy(ring);
    this.ring.quaternion.setFromUnitVectors(X, this.toCuffs);
    for (const [i, a] of [aL, aR].entries()) {
      a.add(cuffs).sub(mid).addScaledVector(up, 0.058);
      const d = a.clone().sub(ring), l = d.length(), s = this.slings[i];
      s.position.copy(ring).addScaledVector(d, 0.5);
      s.scale.y = l;
      s.quaternion.setFromUnitVectors(Y, d.divideScalar(l));
    }
    const hb = this.bones.head.b;
    hb.getWorldPosition(this.head);
    const hq = hb.getWorldQuaternion(new THREE.Quaternion());
    const rest = this.bones.head.pr.clone().multiply(this.bones.head.q0).invert();
    const face = hq.multiply(rest);                      // head's turn from the model's rest frame
    this.eye.dir.set(0, 0, 1).applyQuaternion(face);
    this.eye.up.set(0, 1, 0).applyQuaternion(face);
    this.eye.pos.copy(this.head).addScaledVector(this.eye.up, 0.16).addScaledVector(this.eye.dir, 0.10);
    this.com.copy(cuffs).addScaledVector(up, ARM - 0.1);
  }
}
