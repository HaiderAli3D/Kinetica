// The camera: orbit, pan, zoom, set views, a brief kick on impact. It eases to where it is asked to be.
// At home, and in the set views, it frames the arm and the pad as large as they fit, wherever the pad stands.
import * as THREE from "three";
import { clamp, rad, VU } from "../util.js";
import { lengths, ground } from "../store.js";

const FOV = 27, TAN = Math.tan(rad(FOV) / 2);
/** What is always in the picture (m): the shoulder with its motors, the elbow and the fist on guard, for an arm of these lengths. */
const arm = ([up, fore]) => [[-0.07, -0.11, 0.1], [0.06, -0.11, 0.1], [-0.07, 0.09, 0.1], [0.06, 0.09, -0.1], [-0.05, 0.03, -up - 0.05], [0.06, 0.14, -up - 0.05], [0.0, fore + 0.05, 0.13 - up], [0.0, fore + 0.05, 0.0], [0.0, 0.0, -up - 0.17], [0.0, 0.1, 0.13]];
export const HOME = { az: rad(-17), el: rad(11) };
const LOWER = rad(-8);
const AIR = 1.14;                // how much further away than it could stand: room round the arm, the pad and the way between
const EDGE = 12;                 // px from the bottom that the floor under the pad may come

export class Rig {
  constructor() {
    this.camera = new THREE.PerspectiveCamera(FOV, 1, 0.05, 60);
    this.camera.up.set(0, 0, 1);
    this.view = { ...HOME };
    this.isHome = true;           // nobody has moved it
    this.pad = [];                // corners of the pad
    this.more = [];               // where the punch being thrown starts from
    this.left = this.right = 0;   // px taken by a panel on that side
    this.low = 0;                 // px taken by the replay's timeline at the bottom
    this.free = null;             // {top, low, side}: px kept clear instead of the usual ones, for a film
    this.w = this.h = 600;
    this.aspect = 1;
    this.now = this.fit();
    this.want = { ...this.now };
    this.kickT = 1; this.kickSize = 0; this.kickDir = new THREE.Vector3();
    this.floor = ground();
    this.quick = false;
  }

  resize(w, h) {
    const mine = !this.isHome, d = mine && this.fit(this.want).d;
    this.aspect = w / h;
    this.camera.aspect = this.aspect;
    this.camera.updateProjectionMatrix();
    this.h = h; this.w = w;
    if (!mine) { this.want = this.fit(); this.now = { ...this.want }; return; }
    // somebody has moved the camera: it keeps its way of looking, and as much of the picture as it had
    const k = this.fit(this.want).d / d;
    this.now.d *= k; this.want.d *= k;
  }

  /** The nearest place from which everything that matters is in the picture, clear of the panels and with some air. */
  fit(view = this.view) {
    const { az } = view, down = view.el === HOME.el ? this.lean || 0 : 0, el = view.el + down;
    const ce = Math.cos(el), se = Math.sin(el), ca = Math.cos(az), sa = Math.sin(az);
    const right = [-sa, ca, 0], up = [-se * ca, -se * sa, ce], back = [ce * ca, ce * sa, se], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const P = [...arm(lengths()), ...this.pad, ...this.more].map(p => [dot(p, right), dot(p, up), dot(p, back), 0]);
    // room for tags above and at the sides, for the strip below (share of half the height)
    const { w, h, free } = this, half = h / 2, top = free?.top ?? Math.min(VU(66), h * 0.13), low = free?.low ?? Math.min(Math.max(Math.min(VU(92), h * 0.2), this.low), h * 0.62), side = free?.side ?? Math.min(VU(150), w * clamp(0.07 + (w - 350) / 5000, 0.07, 0.14)), left = this.left ? this.left + VU(20) : side, rest = this.right ? this.right + VU(20) : side;
    const air = free ? 1 : clamp(1 + (w - 420) / 3500, 1, AIR), airy = ([a, b]) => { const m = (a + b) / 2, r = (b - a) / 2 / air; return [m - r, m + r]; };
    const X = airy([-(w / 2 - left) / half, (w / 2 - rest) / half]), Y = airy([-(half - low) / half, (half - top) / half]);
    // the floor under the pad too, or nobody can tell how high the pad stands. It may lie behind the strip at the bottom
    if (this.pad.length) { const n = this.pad.length, g = [0, 1].map(i => this.pad.reduce((s, p) => s + p[i], 0) / n); g.push(this.floor); P.push([dot(g, right), dot(g, up), dot(g, back), (low - EDGE) / half]); }
    let cx = 0, cy = 0, cz = 0, d = 2;
    for (let i = 0; i < 24; i++) {
      let x0 = 9, x1 = -9, y0 = 9, y1 = -9;
      for (const [x, y, z, lift] of P) { const k = 1 / (TAN * Math.max(d - (z - cz), 0.2)); x0 = Math.min(x0, (x - cx) * k); x1 = Math.max(x1, (x - cx) * k); y0 = Math.min(y0, (y - cy) * k + lift); y1 = Math.max(y1, (y - cy) * k + lift); }
      cx += ((x0 + x1) / 2 - (X[0] + X[1]) / 2) * TAN * d; cy += ((y0 + y1) / 2 - (Y[0] + Y[1]) / 2) * TAN * d;
      d = clamp(d * Math.max((x1 - x0) / (X[1] - X[0]), (y1 - y0) / (Y[1] - Y[0])), 1.05, 16);      // far enough for a view that is narrow and high
    }
    cz = 0;
    const at = [0, 1, 2].map(i => right[i] * cx + up[i] * cy + back[i] * cz);
    return { x: at[0], y: at[1], z: at[2], az, el, d };
  }

  /** The pad has a new place (corners and where it faces). settled: nobody is dragging it.
      moved: a punch button put it there, so the picture follows. Otherwise only if it is not in the picture. */
  look2pad(corners, normalZ, moved) {
    this.pad = corners;
    // a pad that faces down is looked at from lower, but the camera stays above the floor's edge-on view and the horizon in
    // the picture. One that faces up is seen well enough from where the camera always is
    this.lean = normalZ < -0.5 ? LOWER : 0;
    if (this.isHome && (moved || !this.shows(corners))) this.ease();
  }

  shows(points) {
    const m = 14;
    return points.every(p => {
      const v = V.fromArray(p).applyMatrix4(this.camera.matrixWorldInverse), z = -v.z;
      const x = (v.x / (z * TAN * this.aspect) + 1) / 2 * this.w, y = (1 - v.y / (z * TAN)) / 2 * this.h;
      return z > 0 && x > m + this.left && x < this.w - m - this.right && y > m && y < this.h - m;
    });
  }

  ease() { this.want = this.fit(); this.quick = false; }

  home() { this.view = { ...HOME }; this.isHome = true; this.ease(); }

  /** az, el in rad, from the robot's right side, positive to its front. */
  look(az, el) {
    // the short way round
    az = this.now.az + Math.atan2(Math.sin(az - this.now.az), Math.cos(az - this.now.az));
    this.view = { az, el };
    this.isHome = true;
    this.ease();
  }

  orbit(dx, dy) {
    this._mine();
    this.want.az -= dx * 0.0052;
    this.want.el = clamp(this.want.el + dy * 0.0052, rad(-20), rad(89.5));
  }

  pan(dx, dy) {
    this._mine();
    const k = this.scaleAt(this.want.d), { right, up } = this.axes();
    for (const [i, a] of ["x", "y", "z"].entries()) this.want[a] = clamp(this.want[a] - right.getComponent(i) * dx * k + up.getComponent(i) * dy * k, -1.5, 1.5);
  }

  /** by > 1 goes away. px, py: pointer from the middle, so the place under it stays put. */
  zoom(by, px = 0, py = 0) {
    this._mine();
    const d = clamp(this.want.d * by, 0.45, 9), k = this.scaleAt(this.want.d) - this.scaleAt(d), { right, up } = this.axes();
    for (const [i, a] of ["x", "y", "z"].entries()) this.want[a] = clamp(this.want[a] + right.getComponent(i) * px * k - up.getComponent(i) * py * k, -1.5, 1.5);
    this.want.d = d;
  }

  _mine() { this.want = { ...this.want }; this.isHome = false; this.quick = true; }

  scaleAt(d) { return 2 * TAN * d / (this.h || 1); }      // m per pixel

  axes() {
    const m = this.camera.matrixWorld.elements;
    return { right: new THREE.Vector3(m[0], m[1], m[2]), up: new THREE.Vector3(m[4], m[5], m[6]), look: new THREE.Vector3(-m[8], -m[9], -m[10]) };
  }

  kick(dir, size) { this.kickT = 0; this.kickSize = size; this.kickDir.copy(dir); }

  step(dt) {
    const s = 1 - Math.exp(-dt * (this.quick ? 28 : 9));
    for (const k in this.now) this.now[k] += (this.want[k] - this.now[k]) * s;
    const { x, y, z, az, el, d } = this.now, c = this.camera;
    c.position.set(x + d * Math.cos(el) * Math.cos(az), y + d * Math.cos(el) * Math.sin(az), Math.max(z + d * Math.sin(el), this.floor + 0.03));
    if (this.kickT < 0.3) {
      this.kickT += dt;
      const a = this.kickSize * Math.exp(-this.kickT * 16) * Math.sin(this.kickT * 75);
      c.position.addScaledVector(this.kickDir, a);
    }
    c.lookAt(x, y, z);
    c.updateMatrixWorld();
  }
}
const V = new THREE.Vector3();
