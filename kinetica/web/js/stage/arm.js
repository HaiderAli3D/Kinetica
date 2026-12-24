// The arm: its meshes under the simulated body poses. Each motor wears a band in its joint's colour and turns to
// its heat colour when it is hot; a hot motor inside a housing shines through it.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { clamp } from "../util.js";
import { S, par } from "../store.js";
import { glove } from "./glove.js";

// The meshes come with colours that name parts. Here colour has a meaning, so: motors plain silver until they are hot,
// the fist blue because it is the thing to grab, printed parts a grey that stands out from the dark room.
const MOTOR = "#9aa3ae", FIST = "#2f86d6", PRINTED = "#3f454c", BASE = "#2b3036", FRAME = "#59616b";
const HEAT = ["#9aa3ae", "#e8a93c", "#f26a1b", "#e0201c"].map(c => new THREE.Color(c));
const BAND = { in: 0.0002, w: 0.0085 };       // m, how far it lies inside the motor's radius, and its width

let steps = null;
/** degC at which a winding has each of these colours: plain until 20 below warm, then warm, hot and at the motor's limit. */
export const heatSteps = () => steps ||= [S.heat.warn - 20, S.heat.warn, S.heat.hold, Math.max(...Object.values(S.heat.fault))];

/** The colour of a winding at t degC, as shown on the arm and in the legend. */
export function heatColor(t, out = new THREE.Color()) {
  const T = heatSteps();
  if (t <= T[0]) return out.copy(HEAT[0]);
  for (let i = 1; i < T.length; i++) {
    if (t <= T[i]) return out.lerpColors(HEAT[i - 1], HEAT[i], (t - T[i - 1]) / (T[i] - T[i - 1]));
  }
  return out.copy(HEAT[T.length - 1]);
}

/** These colours as a bar from left to right: each step, the middle between two, and n shades between hot and the limit. */
export function heatBar(n) {
  const [a, b, c, d] = heatSteps(), T = [a, (a + b) / 2, b, (b + c) / 2, c, ...Array.from({ length: n }, (_, i) => Math.floor(c + (d - c) * (i + 1) / (n + 1))), d];
  return `linear-gradient(90deg, ${T.map(t => "#" + heatColor(t).getHexString()).join(", ")})`;
}

export class Arm {
  constructor(scene) {
    this.root = new THREE.Group();
    scene.add(this.root);
    this.loader = new GLTFLoader();
    this.motors = {};
    this.motorAt = {};
    this.glows = [];              // what shines through: nothing for the floor or the shadows
    this.glowMat = {};
    this.fistParts = [];
    this.groups = [];
    this.names = [];
    this.glow = 0;
  }

  async load(sc) {
    this.sc = sc;
    this.names = sc.bodies.map(b => b.name);
    this.forearm = this.names.indexOf("forearm");
    this.fistR = sc.fist.radius;
    if (this.done) { this._glove(sc); return this.fist(sc.fist_choice); }     // the same meshes after a parameter change
    const mats = new Map();
    const matOf = x => {
      const isFist = x.name.includes("fist"), color = x.joint ? MOTOR : isFist ? FIST : x.kind === "printed" ? (x.name.includes("terminal") ? BASE : PRINTED) : x.name === "BASE" ? BASE : x.kind === "frame" ? FRAME : x.color;
      const key = x.joint || `${color}|${x.metallic}|${x.roughness}`;
      if (!mats.has(key)) {
        const m = new THREE.MeshStandardMaterial({ color, metalness: x.joint ? 0.55 : x.metallic, roughness: x.joint ? 0.42 : isFist ? 0.46 : x.kind === "printed" ? 0.56 : x.roughness });
        if (x.joint) this.motors[x.joint] = m;
        if (isFist) this.fistParts.push(m);
        mats.set(key, m);
      }
      return mats.get(key);
    };
    this.tools = [];
    this.floorZ = Infinity;
    const jobs = [];
    this.byBody = {};
    for (const [body, list] of Object.entries(sc.meshes || {})) {
      const g = this.byBody[body] = new THREE.Group();
      g.matrixAutoUpdate = false;
      this.root.add(g);
      for (const x of list) {
        if (x.joint) {
          const [a, b] = x.bounds;
          const size = [0, 1, 2].map(i => b[i] - a[i]), thin = size.indexOf(Math.min(...size));
          this.motorAt[x.joint] = { body, p: new THREE.Vector3((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2) };
          g.add(this._band(x.joint, this.motorAt[x.joint].p, thin, (par("geometry.motor_diameter") ?? Math.max(...size)) / 2 - BAND.in));
        }
        if (body === "base") this.floorZ = Math.min(this.floorZ, x.bounds[0][2]);
        jobs.push(this.loader.loadAsync(x.url).then(gl => {
          const found = [];
          gl.scene.traverse(o => { if (o.isMesh) { o.material = matOf(x); o.castShadow = o.receiveShadow = true; found.push(o); } });
          if (x.joint) for (const o of found) this._shine(x.joint, o);
          if (x.tool) this.tools.push([x.tool, gl.scene]);
          g.add(gl.scene);
        }));
      }
    }
    await Promise.all(jobs);
    this.done = true;
    this._glove(sc);
    this.fist(sc.fist_choice);
  }

  /** The joint's colour, round its motor. thin: along which of the body's axes the motor turns, r: m. */
  _band(j, p, thin, r) {
    const color = getComputedStyle(document.documentElement).getPropertyValue(`--${j}`).trim();
    const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, BAND.w, 72, 1, true),
      new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.4, roughness: 0.5, side: THREE.DoubleSide }));
    if (thin === 0) m.rotation.z = Math.PI / 2; else if (thin === 2) m.rotation.x = Math.PI / 2;
    m.position.copy(p);
    return m;
  }

  /** The same motor again, drawn over whatever is in front of it, and seen only when it is hot. */
  _shine(j, mesh) {
    const mat = this.glowMat[j] ||= new THREE.ShaderMaterial({
      transparent: true, depthTest: false, depthWrite: false, toneMapped: false, uniforms: { c: { value: new THREE.Color() }, k: { value: 0 } },
      vertexShader: "varying vec3 n, e; void main(){ vec4 p = modelViewMatrix*vec4(position,1.); n = normalize(normalMatrix*normal); e = normalize(-p.xyz); gl_Position = projectionMatrix*p; }",
      fragmentShader: `uniform vec3 c; uniform float k; varying vec3 n, e;
        void main(){ float f = 1. - abs(dot(normalize(n), normalize(e))); if (!gl_FrontFacing) discard;
          gl_FragColor = vec4(c, k * (.30 + .70*f*f));
          #include <colorspace_fragment>
        }`,
    });
    const o = new THREE.Mesh(mesh.geometry, mat);
    o.renderOrder = 3;
    o.position.copy(mesh.position); o.quaternion.copy(mesh.quaternion); o.scale.copy(mesh.scale);
    o.visible = false;
    mesh.parent.add(o);
    o.joint = j;
    this.glows.push(o);
  }

  fist(name) { for (const [t, o] of this.tools) o.visible = t === name; }

  /** The plain fist's foam and glove, for which there is no mesh: drawn as far as the fist touches. */
  _glove(sc) {
    if (sc.fist_choice !== "plain" || this.shell?.r === sc.fist.radius) return;
    if (this.shell) { this.tools = this.tools.filter(([, o]) => o !== this.shell.mesh); this.shell.mesh.removeFromParent(); this.shell.mesh.geometry.dispose(); }
    const m = this.shell?.mesh.material || new THREE.MeshPhysicalMaterial({ color: FIST, roughness: 0.62, metalness: 0, sheen: 0.5, sheenRoughness: 0.5, sheenColor: "#9ed2ff", transparent: true, opacity: 0.8 });
    if (!this.fistParts.includes(m)) this.fistParts.push(m);
    this.shell = { r: sc.fist.radius, mesh: glove(sc.fist.radius, sc.fist.pos, m) };
    this.byBody[sc.fist.body].add(this.shell.mesh);
    this.tools.push(["plain", this.shell.mesh]);
  }

  pose(bodies, names = this.names) {
    names.forEach((n, i) => {
      const g = this.byBody?.[n];
      if (!g) return;
      const o = i * 7;
      g.matrix.compose(P.fromArray(bodies, o), Q.set(bodies[o + 4], bodies[o + 5], bodies[o + 6], bodies[o + 3]), ONE);
      g.matrixWorldNeedsUpdate = true;
    });
  }

  heat(winding, joints) {
    const [cool, warm] = heatSteps();
    joints.forEach((j, i) => {
      const m = this.motors[j], t = winding[i];
      if (!m) return;
      heatColor(t, m.color);
      m.emissive.copy(m.color);
      const k = clamp((t - cool - 2) / 45, 0, 1);
      m.emissiveIntensity = 0.55 * k;
      m.metalness = 0.55 * (1 - 0.8 * clamp((t - cool) / (warm - cool), 0, 1));
      const g = this.glowMat[j];
      if (g) { g.uniforms.c.value.copy(m.color); g.uniforms.k.value = 0.8 * k; }
    });
    for (const o of this.glows) o.visible = this.glowMat[o.joint].uniforms.k.value > 0.02;
  }

  /** Where a motor is now, in the world. */
  motorPos(j, out) {
    const m = this.motorAt[j];
    return m ? out.copy(m.p).applyMatrix4(this.byBody[m.body].matrix) : null;
  }

  light(on, dt) {
    this.glow += ((on ? 1 : 0) - this.glow) * Math.min(1, dt * 18);
    for (const m of this.fistParts) { m.emissive.set("#4fb0ff"); m.emissiveIntensity = 0.42 * this.glow; }
  }
}
const P = new THREE.Vector3(), Q = new THREE.Quaternion(), ONE = new THREE.Vector3(1, 1, 1);
