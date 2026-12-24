// The pad or the bag: how it looks, how it dents, and where a pointer meets it.
import * as THREE from "three";
import { clamp } from "../util.js";
import { ground } from "../store.js";

const LEATHER = "#43281d", DEEP = { firm: 0.1, soft: 0.17, bag: 0.2 };
const SKIN = 0.012;              // m of the pad that are left behind a fist that is in as deep as it goes

/** The two directions of the face, the first as level as it can be: the same as the engine's. */
export function faceAxes(n) {
  const a = new THREE.Vector3(0, 0, 1).cross(n);
  if (a.length() < 1e-6) a.set(1, 0, 0);
  a.normalize();
  return [a, new THREE.Vector3().crossVectors(n, a)];
}

function print(round) {
  const c = document.createElement("canvas"), N = c.width = c.height = 512, g = c.getContext("2d");
  g.fillStyle = "#ffffff"; g.fillRect(0, 0, N, N);
  for (let i = 0; i < 5000; i++) { g.fillStyle = `rgba(0,0,0,${Math.random() * 0.05})`; g.fillRect(Math.random() * N, Math.random() * N, 2, 2); }
  if (!round) {
    g.strokeStyle = "rgba(0,0,0,.28)"; g.lineWidth = 3; g.setLineDash([11, 7]);
    g.beginPath(); g.roundRect(34, 34, N - 68, N - 68, 34); g.stroke(); g.setLineDash([]);
  }
  return new THREE.CanvasTexture(Object.assign(c, {}));
}

function marks() {
  const c = document.createElement("canvas"), N = c.width = c.height = 512, g = c.getContext("2d"), m = N / 2;
  g.strokeStyle = g.fillStyle = "rgba(246,243,238,.92)";
  g.lineWidth = 13; g.beginPath(); g.arc(m, m, 168, 0, 7); g.stroke();
  g.lineWidth = 9; g.beginPath(); g.arc(m, m, 88, 0, 7); g.stroke();
  g.beginPath(); g.arc(m, m, 17, 0, 7); g.fill();
  const t = new THREE.CanvasTexture(c);
  t.anisotropy = 8; t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export class Pad {
  constructor(scene) {
    this.root = new THREE.Group();               // z of the group: out of the face
    scene.add(this.root);
    this.half = 0.15;
    this.kind = "firm";
    this.normal = new THREE.Vector3(0, -1, 0);
    this.a1 = new THREE.Vector3(1, 0, 0); this.a2 = new THREE.Vector3(0, 0, 1);
    this.dentU = { dent: { value: new THREE.Vector3() }, dentW: { value: 0.068 } };
    this.bagU = { dentB: { value: new THREE.Vector4() }, dentN: { value: new THREE.Vector3(0, 0, 1) } };      // the same on the bag, in its own frame
    this.depth = 0; this.dv = 0;
    this.marks = marks();
    this.box = {};
    for (const k of ["firm", "soft"]) this.root.add(this.box[k] = this._pad(DEEP[k], k === "soft" ? 0.05 : 0.028));
    this.ghost = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.BoxGeometry(0.3, 0.3, 0.1)), new THREE.LineDashedMaterial({ color: "#c5ced7", dashSize: 0.018, gapSize: 0.014, toneMapped: false }));
    this.ghost.computeLineDistances();
    this.ghost.position.z = -0.05;
    this.root.add(this.ghost);
    this._bag(scene);
    this._aim();
    this._stand(scene);
    this.far = false;
    this.glow = 0;
  }

  _leather(map) {
    const m = new THREE.MeshStandardMaterial({ color: LEATHER, roughness: 0.72, metalness: 0, map });
    m.onBeforeCompile = sh => {
      Object.assign(sh.uniforms, this.dentU);
      sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nuniform vec3 dent; uniform float dentW;")
        .replace("#include <beginnormal_vertex>", `#include <beginnormal_vertex>
          vec2 dr = position.xy - dent.xy; float dg = dent.z * exp(-dot(dr,dr)/(dentW*dentW)), df = smoothstep(-.06, -.012, position.z);
          objectNormal = normalize(objectNormal + vec3(-2.*dr*dg/(dentW*dentW), 0.) * df);`)
        .replace("#include <begin_vertex>", "#include <begin_vertex>\ntransformed.z -= dg * df;");
    };
    return m;
  }

  _pad(deep, r) {
    const h = this.half, g = new THREE.BoxGeometry(2 * h, 2 * h, deep, 44, 44, 10), p = g.attributes.position, nm = g.attributes.normal;
    const v = new THREE.Vector3(), q = new THREE.Vector3();
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i);
      q.set(clamp(v.x, r - h, h - r), clamp(v.y, r - h, h - r), clamp(v.z, r - deep / 2, deep / 2 - r));
      v.sub(q);
      if (v.lengthSq() > 1e-12) v.normalize();
      nm.setXYZ(i, v.x, v.y, v.z);
      p.setXYZ(i, q.x + v.x * r, q.y + v.y * r, q.z + v.z * r - deep / 2);
    }
    const m = new THREE.Mesh(g, this.mat = this.mat || this._leather(print()));
    m.castShadow = m.receiveShadow = true;
    const top = new THREE.PlaneGeometry(2 * h - 2 * r, 2 * h - 2 * r, 40, 40), mm = this.markMat = this.markMat || this._leather(this.marks);
    mm.color.set("#dfe5ea"); mm.transparent = true; mm.polygonOffset = true; mm.polygonOffsetFactor = -2; mm.roughness = 0.7;
    const f = new THREE.Mesh(top, mm);
    f.position.z = 0.0006;
    f.receiveShadow = true;
    const o = new THREE.Group();
    o.add(m, f);
    o.userData.deep = deep;
    return o;
  }

  _bag(scene) {
    this.bag = new THREE.Group();
    this.bag.matrixAutoUpdate = false;
    this.bag.visible = false;
    scene.add(this.bag);
    // a replay may need it before the live arm has had one; a scene with a bag brings its own sizes
    this._shapes([{ name: "bag", size: [0.15, 0.9], pos: [0, 0, -1] }, { name: "bag_rope", size: [0.006, 0.55], pos: [0, 0, -0.275] }]);
  }

  /** The bag's shapes come with the scene. */
  setScene(sc) {
    const b = sc.bodies.find(x => x.name === "bag");
    if (b) this._shapes(b.shapes);
  }

  _shapes(list) {
    this.bag.clear();
    for (const s of list) {
      const [r, h] = s.size, rope = s.name.includes("rope");
      const g = rope ? new THREE.CylinderGeometry(r, r, h, 12) : new THREE.CapsuleGeometry(r, Math.max(h - 2 * r * 0.35, 0.01), 10, 96, 60);
      if (!rope) { g.scale(1, h / (Math.max(h - 2 * r * 0.35, 0.01) + 2 * r), 1); }
      const m = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ color: rope ? "#9aa3ad" : LEATHER, roughness: 0.74, map: rope ? null : print(true) }));
      if (!rope) { this.skin = m; this._soft(m.material); }
      m.rotation.x = Math.PI / 2;
      m.position.fromArray(s.pos);
      m.castShadow = m.receiveShadow = true;
      m.updateMatrix();
      this.bag.add(m);
    }
  }

  /** The bag gives way round the fist, on the side it is hit from. */
  _soft(m) {
    m.onBeforeCompile = sh => {
      Object.assign(sh.uniforms, this.bagU, { dentW: this.dentU.dentW });
      sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nuniform vec4 dentB; uniform vec3 dentN; uniform float dentW;")
        .replace("#include <beginnormal_vertex>", `#include <beginnormal_vertex>
          vec3 dq = position - dentB.xyz; vec3 dr = dq - dentN*dot(dq, dentN); float dg = dentB.w * exp(-dot(dr,dr)/(dentW*dentW)) * step(0., dot(objectNormal, dentN));
          objectNormal = normalize(objectNormal - 2.*dr*dg/(dentW*dentW));`)
        .replace("#include <begin_vertex>", "#include <begin_vertex>\ntransformed -= dentN * dg;");
    };
  }

  /** What holds it up: a rod from its back to the floor, or to the ceiling when it faces down. */
  _stand(scene) {
    const m = new THREE.MeshStandardMaterial({ color: "#2c3035", roughness: 0.6, metalness: 0.4 }), one = new THREE.CylinderGeometry(0.009, 0.009, 1, 16);
    const add = g => { const x = new THREE.Mesh(g, m); x.castShadow = x.receiveShadow = true; scene.add(x); return x; };
    this.stand = { arm: add(one), rod: add(one), foot: add(new THREE.CylinderGeometry(0.085, 0.09, 0.012, 48)) };
    this.stand.rod.rotation.x = this.stand.foot.rotation.x = Math.PI / 2;
    this.floor = ground();
  }

  _hold(kind) {
    const s = this.stand, on = kind === "firm" || kind === "soft";
    for (const k in s) s[k].visible = on && this.op === 1;                  // not when it would stand before the arm
    if (!on) return;
    const back = P.copy(this.root.position).addScaledVector(this.normal, -DEEP[kind]), up = this.normal.z < -0.5, n = this.normal;
    // out of the back, and past the edge of the pad when the pad lies flat
    const out = Math.abs(n.z) > 0.7 ? 0.02 : 0.05, end = V.copy(back).addScaledVector(n, -out);
    s.arm.position.copy(back).lerp(end, 0.5); s.arm.scale.y = out;
    s.arm.quaternion.setFromUnitVectors(UP, W.copy(n));
    const z1 = up ? 2.2 : this.floor, len = Math.abs(end.z - z1);
    s.rod.position.set(end.x, end.y, (end.z + z1) / 2); s.rod.scale.y = Math.max(len, 0.001);
    s.rod.visible = s.rod.visible && (up || end.z > z1);
    s.foot.visible = s.foot.visible && !up;
    s.foot.position.set(end.x, end.y, this.floor + 0.006);
  }

  _aim() {
    const c = document.createElement("canvas"), N = c.width = c.height = 128, g = c.getContext("2d");
    for (const [c2, w, r] of [["rgba(6,18,30,.6)", 17, 13], ["#a6d8ff", 10, 9]]) {
      g.strokeStyle = g.fillStyle = c2; g.lineWidth = w; g.beginPath(); g.arc(64, 64, 44, 0, 7); g.stroke();
      g.beginPath(); g.arc(64, 64, r, 0, 7); g.fill();
    }
    this.aim = new THREE.Mesh(new THREE.PlaneGeometry(0.075, 0.075), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthTest: false, toneMapped: false, side: THREE.DoubleSide }));
    this.aim.renderOrder = 6;
    this.aim.visible = false;
    this.root.add(this.aim);
  }

  /** far: the fist cannot get there, so it is drawn as an outline. eye: where the camera is; seen from behind,
      where it would hide the arm, the pad lets the arm show through. */
  place(pos, normal, kind, bodies, names, far = false, eye = null) {
    this.kind = kind;
    this.far = far;
    const thin = !!eye && kind !== "none" && P.copy(eye).sub(V.fromArray(pos)).normalize().dot(W.fromArray(normal)) < -0.35, op = far ? 0.32 : thin ? 0.3 : 1;
    if (op !== this.op) {
      this.op = op;
      for (const m of [this.mat, ...this.bag.children.map(x => x.material)]) { if (m.transparent !== op < 1) { m.transparent = op < 1; m.depthWrite = op === 1; m.needsUpdate = true; } m.opacity = op; }
      this.markMat.opacity = op;
    }
    this.root.position.fromArray(pos);
    this.normal.fromArray(normal);
    [this.a1, this.a2] = faceAxes(this.normal);
    this.root.quaternion.setFromRotationMatrix(M.makeBasis(this.a1, this.a2, this.normal));
    this.root.updateMatrixWorld();
    this.box.firm.visible = kind === "firm";
    this.box.soft.visible = kind === "soft";
    this.ghost.visible = kind === "none" || far && kind !== "bag";
    this._hold(kind);
    const i = names ? names.indexOf("bag") : -1;
    this.bag.visible = kind === "bag" && i >= 0;
    if (this.bag.visible) {
      const o = i * 7;
      this.bag.matrix.compose(P.fromArray(bodies, o), Q.set(bodies[o + 4], bodies[o + 5], bodies[o + 6], bodies[o + 3]), ONE);
      this.bag.matrixWorldNeedsUpdate = true;
    }
  }

  /** Follow the fist in while it presses, and spring back after. */
  dent(depth, fist, dt) {
    if (depth > 0.0005) {
      this.dv = 0;
      this.depth = depth;
      const r = P.fromArray(fist).sub(this.root.position);
      this.dentU.dent.value.set(clamp(r.dot(this.a1), -this.half, this.half), clamp(r.dot(this.a2), -this.half, this.half), 0);
    } else if (this.depth !== 0) {
      this.dv += (-this.depth * 2600 - this.dv * 46) * dt;
      this.depth += this.dv * dt;
      if (Math.abs(this.depth) < 2e-4 && Math.abs(this.dv) < 0.02) this.depth = this.dv = 0;
    }
    const deep = this.dentU.dent.value.z = clamp(this.depth, -0.012, (DEEP[this.kind] || 0.1) - SKIN);
    if (this.kind === "bag" && this.skin) {
      const d = this.dentU.dent.value, inv = M.copy(this.bag.matrix).multiply(this.skin.matrix).invert(), at = V.copy(this.root.position).addScaledVector(this.a1, d.x).addScaledVector(this.a2, d.y).applyMatrix4(inv);
      this.bagU.dentB.value.set(at.x, at.y, at.z, deep);
      this.bagU.dentN.value.copy(this.normal).transformDirection(inv);
    }
  }

  light(on, dt) {
    this.glow += ((on ? 1 : 0) - this.glow) * Math.min(1, dt * 18);
    this.mat.emissive.set("#8c6a5a"); this.mat.emissiveIntensity = 0.16 * this.glow;
  }

  /** Where a ray meets the pad: {uv, t} on the face, or null. A spot on the face when the face is what the eye
      sees there; through the side or the back, the middle of the way through. */
  pick(ray) {
    if (this.kind === "none") return null;
    if (this.kind === "bag") return this._pickBag(ray);
    const o = V.copy(ray.origin).sub(this.root.position), L = [o.dot(this.a1), o.dot(this.a2), o.dot(this.normal)];
    const D = [ray.direction.dot(this.a1), ray.direction.dot(this.a2), ray.direction.dot(this.normal)];
    const e = 0.008, h = this.half + e, box = [[-h, h], [-h, h], [-DEEP[this.kind] - e, e]];
    let t0 = 0, t1 = Infinity, side = -1;
    for (let k = 0; k < 3; k++) {
      if (Math.abs(D[k]) < 1e-9) { if (L[k] < box[k][0] || L[k] > box[k][1]) return null; continue; }
      let a = (box[k][0] - L[k]) / D[k], b = (box[k][1] - L[k]) / D[k];
      if (a > b) [a, b] = [b, a];
      if (a > t0) { t0 = a; side = k; }
      t1 = Math.min(t1, b);
    }
    if (t0 > t1) return null;
    const t = side === 2 && D[2] < 0 ? -L[2] / D[2] : (t0 + t1) / 2, edge = this.half - 0.01;
    return { t: t0, uv: [clamp(L[0] + D[0] * t, -edge, edge), clamp(L[1] + D[1] * t, -edge, edge)] };
  }

  _pickBag(ray) {
    const hit = new THREE.Raycaster(ray.origin, ray.direction).intersectObjects(this.bag.children, false)[0];
    if (!hit) return null;
    const r = hit.point.clone().sub(this.root.position), edge = this.half - 0.03;
    return { t: hit.distance, uv: [clamp(r.dot(this.a1), -edge, edge), clamp(r.dot(this.a2), -edge, edge)] };
  }

  point(uv, out = new THREE.Vector3()) { return out.copy(this.root.position).addScaledVector(this.a1, uv[0]).addScaledVector(this.a2, uv[1]); }

  /** taken: s since a strike at it was asked for. The mark draws together at once and then stands, so the click is seen to have been taken. */
  showAim(uv, taken = null) {
    this.aim.visible = !!uv;
    if (!uv) return;
    this.aim.position.set(uv[0], uv[1], 0.004);
    this.aim.scale.setScalar(taken === null ? 1 : 0.86 + 1.1 * Math.exp(-taken * 16));
  }
}
const UP = new THREE.Vector3(0, 1, 0), W = new THREE.Vector3(), P = new THREE.Vector3(), Q = new THREE.Quaternion(), M = new THREE.Matrix4(), ONE = new THREE.Vector3(1, 1, 1), V = new THREE.Vector3();
