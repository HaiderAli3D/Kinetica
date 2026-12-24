// The tilt handle: a small joystick that stands at the edge of the pad and points where the pad faces. It is there
// whenever there is a pad to angle, quiet until the pointer comes near. It keeps to the edge where it is
// clear of the fist, the arm and the face, so it never takes a click that is meant for them.
import * as THREE from "three";
import { clamp, el, svg, flip, VU } from "../util.js";

const STICK = 0.085;             // m, from its foot to the knob
const OFF = 0.045;               // m, from the pad's edge to its foot
const OUT = 0.78;                // of the stick's length: further out than this it lies flat in the drag's plane
const EDGES = [[0, 1, 0], [1, 0, 30], [-1, 0, 30], [0, -1, 45]];      // along the face's two axes, and px of dislike: above the pad first
const LOOK = 0.1;                // s, between two looks for a better edge
const SWAP = 25;                 // px, how much better another edge has to be

export class Tilt {
  constructor(scene, overlay) {
    this.mat = new THREE.MeshStandardMaterial({ color: "#3f97e6", roughness: 0.35, emissive: "#3f97e6", emissiveIntensity: 0.25, transparent: true, opacity: 0.6 });
    const add = g => { const m = new THREE.Mesh(g, this.mat); m.rotation.x = Math.PI / 2; this.stick.add(m); return m; };
    this.stick = new THREE.Group();
    this.knob = add(new THREE.SphereGeometry(0.0165, 28, 18)); this.knob.position.z = STICK;
    add(new THREE.CylinderGeometry(0.0032, 0.0045, STICK, 14)).position.z = STICK / 2;
    add(new THREE.CylinderGeometry(0.013, 0.013, 0.004, 24));
    this.link = new THREE.Mesh(new THREE.CylinderGeometry(0.0032, 0.0032, 1, 10), this.mat);       // what joins it to the pad
    this.stick.visible = this.link.visible = false;
    scene.add(this.stick, this.link);
    this.label = el("div.grab-tag", { hidden: true }, svg('<path d="M4 12a8 8 0 0 1 14-5.300M20 12a8 8 0 0 1-14 5.300M18 2.500v4.500h-4.500M6 21.500V17h4.500"/>'), "Tilt");
    overlay.append(this.label);
    this.on = false;
    this.edge = EDGES[0];
    this.at = new THREE.Vector3(0, 0.2, 0);      // m, its foot from the middle of the face, along the face's axes and normal
    this.foot = new THREE.Vector3(); this.tip = new THREE.Vector3();
    this.held = null;                            // where the foot stays while a hand leans the stick
    this.looked = -9;
  }

  /** Each picture. g: the stage, on: there is a pad to angle, hot: the pointer is on it. */
  step(dt, now, g, on, hot) {
    const pad = g.pad, fresh = on && !this.on;
    this.on = this.stick.visible = this.link.visible = on;
    if (this.label.hidden === on) this.label.hidden = !on;
    if (!on) return;
    if (this.held) this.foot.copy(this.held);
    else {
      if (fresh || now - this.looked > LOOK && g.view.state !== "strike") { this.looked = now; this._choose(g); }
      T.copy(this._rest(pad));
      this.at.lerp(T, fresh ? 1 : 1 - Math.exp(-dt * 12));
      this._world(pad, this.at, this.foot);
    }
    this.tip.copy(this.foot).addScaledVector(pad.normal, STICK);
    this.stick.position.copy(this.foot);
    this.stick.quaternion.copy(pad.root.quaternion);
    // to the nearest place on the pad's edge
    const r = A.copy(this.foot).sub(pad.root.position), h = pad.half - 0.006;
    B.copy(pad.root.position).addScaledVector(pad.a1, clamp(r.dot(pad.a1), -h, h)).addScaledVector(pad.a2, clamp(r.dot(pad.a2), -h, h)).addScaledVector(pad.normal, -0.02);
    A.copy(this.foot).sub(B);
    const len = A.length();
    this.link.visible = len > 0.004;
    this.link.position.copy(B).addScaledVector(A, 0.5);
    this.link.scale.y = Math.max(len, 0.001);
    this.link.quaternion.setFromUnitVectors(Y, A.normalize());

    this.mat.opacity += ((hot ? 1 : 0.6) - this.mat.opacity) * Math.min(1, dt * 16);
    this.mat.emissiveIntensity = hot ? 0.9 : 0.25;
    this.knob.scale.setScalar(hot ? 1.3 : 1);
    const [x, y, z] = this.px = g.project(this.tip);
    this.pxFoot = g.project(this.foot);
    flip(this.label, "hot", hot);
    flip(this.label, "few", !hot && g.few);                    // a view with no room for a word that only names
    this.label.style.transform = `translate(${x.toFixed(1)}px, ${(y < VU(46) ? y + VU(30) : y - VU(30)).toFixed(1)}px) translate(-50%, -50%)`;      // under it at the top of the picture
    this.box = z > 0 ? { x0: x - VU(36), x1: x + VU(36), y0: y - VU(44), y1: y + VU(14) } : null;
  }

  _rest(pad) { const d = pad.half + OFF; return C.set(this.edge[0] * d, this.edge[1] * d, 0); }

  _world(pad, at, out) { return out.copy(pad.root.position).addScaledVector(pad.a1, at.x).addScaledVector(pad.a2, at.y).addScaledVector(pad.normal, at.z); }

  /** The edge where the knob and its word are clear of the fist, the arm, the pad itself and the panels. */
  _choose(g) {
    const v = g.view, fist = g.project(v.fist), elbow = g.project(v.elbow), r = Math.max(28, g.pxPerM(v.fist) * 0.075), away = (d, least) => Math.max(0, least - d), covers = g.covers(this.looked);
    let best = null, mine = Infinity;
    for (const e of EDGES) {
      const d = g.pad.half + OFF, p = this._world(g.pad, C.set(e[0] * d, e[1] * d, 0), D).addScaledVector(g.pad.normal, STICK), [x, y, z] = g.project(p);
      let c = e[2];
      if (z <= 0) c += 1e6;
      for (const [dx, dy] of [[0, 0], [-15, 0], [15, 0], [0, -15], [0, 15]]) if (g.pad.pick(g.input.ray(x + dx, y + dy))) c += 60;
      c += away(Math.hypot(x - fist[0], y - fist[1]), r + 34) * 5 + away(Math.hypot(x - fist[0], y - VU(30) - fist[1]), r + 26) * 3;
      c += away(fromLine(x, y, fist, elbow), 34) * 3;
      if (x < VU(44) || x > g.w - VU(44) || y < VU(56) || y > g.h - VU(24)) c += 400;
      for (const o of covers) if (x > o.x0 - VU(40) && x < o.x1 + VU(40) && y > o.y0 - VU(18) && y < o.y1 + VU(48)) c += 300;
      if (e === this.edge) mine = c;
      if (!best || c < best[0]) best = [c, e];
    }
    if (best[0] < mine - SWAP) this.edge = best[1];
  }

  /** Whether the pointer is on it. pad: it is on the pad too, which keeps every click but those on the knob itself. */
  pick(px, py, pad) {
    if (!this.on || !this.box) return false;
    const [x, y] = this.px, d = Math.hypot(px - x, py - y);
    if (d < 14) return true;
    const b = this.box;
    return !pad && (d < 32 || fromLine(px, py, this.px, this.pxFoot) < 14 || px > b.x0 && px < b.x1 && py > b.y0 && py < b.y1);
  }

  /** Take hold of it. Its tip moves in the plane of the drag round its foot: well out from the foot it points that
      way, and drawn in to the foot it comes up to face the eye. */
  grip(h, input, px, py) {
    const n = input.g.pad.normal, c = this.held = this.foot.clone();
    h.n = input.facing(); h.c = c.dot(h.n);
    const out = n.dot(h.n), flat = n.clone().addScaledVector(h.n, -out), th = Math.asin(clamp(Math.abs(out), 0, 1));
    h.near = out < -0.05 ? -1 : 1;
    const r = th < 0.02 ? STICK : STICK * OUT * (1 - th / (Math.PI / 2));
    h.off = c.clone().addScaledVector(flat.lengthSq() > 1e-9 ? flat.normalize() : flat, r).sub(input.on(h, px, py));
  }

  /** The way the pad faces with the hand where it is now. */
  lean(h, input) {
    const p = input.on(h, h.x, h.y).add(h.off).sub(this.held), r = p.length() / (STICK * OUT);
    if (r >= 1) { h.near = 1; return p.normalize(); }
    const th = r * Math.PI / 2;
    return p.setLength(Math.sin(th)).addScaledVector(h.n, h.near * Math.cos(th)).normalize();
  }

  /** The hand is off: the foot goes back to the pad's edge, from where it is. */
  letGo(pad) {
    if (!this.held) return;
    const r = this.held.sub(pad.root.position);
    this.at.set(r.dot(pad.a1), r.dot(pad.a2), r.dot(pad.normal));
    this.held = null;
  }
}

/** Pixels from a point to the line between two places on the screen. */
export function fromLine(x, y, [ax, ay], [bx, by]) {
  const dx = bx - ax, dy = by - ay, k = clamp(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1), 0, 1);
  return Math.hypot(x - ax - k * dx, y - ay - k * dy);
}
const A = new THREE.Vector3(), B = new THREE.Vector3(), C = new THREE.Vector3(), D = new THREE.Vector3(), T = new THREE.Vector3(), Y = new THREE.Vector3(0, 1, 0);
