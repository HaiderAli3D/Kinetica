// The mouse on the stage. Whatever is under the pointer when it goes down owns the drag.
import * as THREE from "three";
import { link } from "../link.js";
import { S, bus, swings } from "../store.js";
import { clamp, rad, deg, num } from "../util.js";
import { fromLine } from "./tilt.js";

const CLICK_PX = 4, CLICK_S = 0.25;
const NOTCH = 0.00035;           // m of depth for each unit of the wheel
const SQUARE = Math.cos(35 * Math.PI / 180);

export class Input {
  constructor(stage) {
    this.g = stage;
    this.held = null;
    this.hot = null;
    this.px = this.py = -1;
    this.undo = [];
    this.local = null;           // the pad where the hand has put it, until the engine has it there too
    this.goal = null;
    this.aimed = null;           // {uv, n}: the spot of the pad the engine was last told of
    this.restT = 0;
    const c = this.c = stage.canvas;
    c.addEventListener("pointerdown", e => this.down(e));
    c.addEventListener("pointermove", e => this.move(e));
    c.addEventListener("pointerup", e => this.up(e));
    c.addEventListener("pointercancel", e => this.up(e, true));
    c.addEventListener("lostpointercapture", e => { if (this.held && this.held.pointer === e.pointerId) this.up(e, true); });
    c.addEventListener("pointerleave", () => { if (!this.held) { this.px = -1; this.setHot(null); } });
    // on the whole stage: a tag under the pointer is no reason not to zoom. A panel keeps its own wheel
    stage.box.addEventListener("wheel", e => { if (!e.target.closest("#hud > *, .pop")) this.wheel(e); }, { passive: false });
    c.addEventListener("dblclick", e => { if (this.pick(...this.xy(e)).what === "space") this.g.rig.home(); });
    c.addEventListener("contextmenu", e => e.preventDefault());
  }

  xy(e) { const r = this.c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }

  ray(px, py) {
    const g = this.g;
    R.setFromCamera(N.set(px / g.w * 2 - 1, 1 - py / g.h * 2), g.rig.camera);
    return R.ray;
  }

  /** The way a drag cannot go: straight at the eye. Seen nearly from the side, the front or above, that is the
      robot's own axis, so a drag from the side stays in the punching plane and the other two numbers stay put. */
  facing() {
    const { look } = this.g.rig.axes(), n = look.clone().negate();
    for (const k of ["x", "y", "z"]) if (Math.abs(n[k]) > SQUARE) return new THREE.Vector3().setComponent("xyz".indexOf(k), Math.sign(n[k]));
    return n;
  }

  /** Take hold of the point p at the pointer. */
  grip(h, p, px, py) {
    h.n = this.facing();
    h.c = p.dot(h.n);
    h.off = p.clone().sub(this.on(h, px, py));
  }

  /** The point under the pointer on the plane of the drag. */
  on(h, px, py) {
    const ray = this.ray(px, py), t = (h.c - ray.origin.dot(h.n)) / ray.direction.dot(h.n);
    return new THREE.Vector3().copy(ray.origin).addScaledVector(ray.direction, clamp(t, 0.1, 9));
  }

  pick(px, py) {
    const g = this.g, v = g.view;
    if (!v) return { what: "space" };
    const near = (p, r) => { const [x, y, z] = g.project(p); return z > 0 && Math.hypot(px - x, py - y) < r; };
    if (near(v.fist, Math.max(28, g.pxPerM(v.fist) * 0.07))) return { what: "fist" };
    const hit = g.pad.pick(this.ray(px, py));
    if (g.tilt.pick(px, py, !!hit)) return { what: "tilt" };
    if (swings() && near(v.elbow, Math.max(26, g.pxPerM(v.elbow) * 0.078))) return { what: "elbow" };
    // the rest of the arm can be taken hold of too: the forearm moves the fist, the upper arm swings the elbow
    const f = g.project(v.fist), e = g.project(v.elbow), s = g.project([0, 0, 0]), wide = Math.max(16, g.pxPerM(v.elbow) * 0.034);
    const limb = f[2] < 0 || e[2] < 0 || s[2] < 0 ? null : fromLine(px, py, f, e) < wide ? "fist" : fromLine(px, py, s, e) < wide && swings() ? "elbow" : null;
    if (limb && !(hit && hit.t < (limb === "fist" ? f[2] : e[2]) - 0.05)) return { what: limb };
    if (hit) return { what: "pad", uv: hit.uv };
    return { what: "space" };
  }

  setHot(h) {
    this.hot = h;
    const what = this.held?.what || h?.what;
    this.c.style.cursor = this.held ? (what === "pad" && !this.held.moved ? "pointer" : "grabbing") : { fist: "grab", tilt: "grab", elbow: "grab", pad: "pointer" }[what] || "default";
    this.g.pad.showAim(!this.held && h?.what === "pad" ? h.uv : null);
  }

  /** Tell the engine where a hand points at the pad, once it rests there: it works out what a click would give. */
  _point(now) {
    const uv = !this.held && this.g.view?.live && this.hot?.what === "pad" ? this.hot.uv : null, a = this.aimed;
    if (!uv) { if (a) { this.aimed = null; link.send("aim"); } return; }
    if (!this.lastUv || Math.hypot(uv[0] - this.lastUv[0], uv[1] - this.lastUv[1]) > 0.002) { this.lastUv = uv; this.restT = now; }
    if (now - this.restT > 0.07 && (!a || Math.hypot(uv[0] - a.uv[0], uv[1] - a.uv[1]) > 0.004)) this.aimed = { uv, n: link.send("aim", { uv }) };
  }

  /** Each picture: what is under a pointer that rests while the arm moves. */
  step(now) {
    if (!this.held && this.px >= 0) this.setHot(this.pick(this.px, this.py));
    this._point(now);
    if (this.local && !this.held && S.frame && S.frame.ack >= this.local.n && now - this.local.since > 0.12) this.local = null;
  }

  down(e) {
    if (this.held) return;
    const [px, py] = this.xy(e);
    this.g.impact.wake();
    if (document.activeElement && document.activeElement !== document.body) document.activeElement.blur();
    const what = e.button === 0 ? this.pick(px, py) : { what: "pan" };
    if (e.button > 2) return;
    const h = this.held = { ...what, pointer: e.pointerId, x0: px, y0: py, x: px, y: py, t0: performance.now(), moved: false };
    try { this.c.setPointerCapture(e.pointerId); } catch { /* the pointer has gone already */ }
    const v = this.g.view, pad = this.g.pad;
    if (["fist", "pad", "tilt", "elbow"].includes(h.what) && !v.live) this.g.toLive();
    if (h.what === "fist") {
      this.grip(h, new THREE.Vector3().fromArray(v.fist), px, py);
      if (e.shiftKey && swings()) h.what = "elbow";
      else { this.goal = new THREE.Vector3().fromArray(v.fist); bus.emit("grab"); }
    }
    if (h.what === "elbow") this._elbow(h, v);
    if (h.what === "pad") this.grip(h, pad.root.position, px, py);
    if (h.what === "tilt") this.g.tilt.grip(h, this, px, py);
    this.setHot(this.hot);
  }

  move(e) {
    const [px, py] = this.xy(e);
    this.px = px; this.py = py;
    this.shift = e.shiftKey;
    const h = this.held;
    if (!h) return this.setHot(this.pick(px, py));
    if (e.pointerId !== h.pointer) return;
    const dx = px - h.x, dy = py - h.y;
    h.x = px; h.y = py;
    if (!h.moved && Math.hypot(px - h.x0, py - h.y0) > (["pad", "space", "tilt"].includes(h.what) ? CLICK_PX : 1)) {
      h.moved = true;
      if (h.what === "pad" || h.what === "tilt") this._remember();
      if (h.what === "space") return this.g.rig.orbit(px - h.x0, py - h.y0);
      this.setHot(this.hot);
    }
    if (!h.moved) return;
    if (h.what === "space") this.g.rig.orbit(dx, dy);
    else if (h.what === "pan") this.g.rig.pan(dx, dy);
    else this._drag();
  }

  _drag() {
    const h = this.held;
    if (h.what === "fist") {
      const p = this.on(h, h.x, h.y).add(h.off);
      this.goal = p;
      link.send("goal", { pos: p.toArray(), drag: true });
      h.from = h.from || p.clone();
      if (h.from.distanceTo(p) > 0.05) bus.emit("did", "fist");
    } else if (h.what === "pad") {
      const p = this.on(h, h.x, h.y).add(h.off).clampScalar(-1.2, 1.2);
      p.z = Math.max(p.z, this.g.room.z + 0.12);
      this.local = { pos: p.toArray(), normal: this.g.pad.normal.toArray(), since: performance.now() / 1000 };
      this.local.n = link.send("pad", { pos: this.local.pos });
      if (Math.hypot(h.x - h.x0, h.y - h.y0) > 14) bus.emit("did", "pad");
    } else if (h.what === "tilt") {
      const n = this.g.tilt.lean(h, this);
      let turn = Math.hypot(n.x, n.y) < 1e-6 ? 0 : Math.atan2(n.x, -n.y), tilt = Math.asin(clamp(n.z, -1, 1));
      if (this.shift) { const s = rad(15); turn = Math.round(turn / s) * s; tilt = Math.round(tilt / s) * s; }
      this.local = { pos: this.g.pad.root.position.toArray(), since: performance.now() / 1000,
        normal: [Math.sin(turn) * Math.cos(tilt), -Math.cos(turn) * Math.cos(tilt), Math.sin(tilt)] };
      this.local.n = link.send("pad", { normal: this.local.normal });
      this.g.say(`Turn ${num(deg(turn))}\u00b0  Tilt ${num(deg(tilt))}\u00b0`, h.x, h.y);
    } else if (h.what === "elbow") {
      const s = clamp(((h.x - h.x0) * h.s[0] + (h.y - h.y0) * h.s[1]) / h.len2, -2, 2);
      let v = h.v0 + s * Math.PI / 2;
      v = Math.atan2(Math.sin(v), Math.cos(v));
      link.send("swivel", { value: v });
      this.g.say(`Elbow ${num(deg(v))}\u00b0`, h.x, h.y);
    }
  }

  /** The way the elbow goes on the screen when it swings a quarter turn out, and from what swivel. */
  _elbow(h, v) {
    const u = new THREE.Vector3().fromArray(v.fist).normalize(), e = new THREE.Vector3().fromArray(v.elbow);
    const c = u.clone().multiplyScalar(e.dot(u)), r = e.clone().sub(c), out = r.clone().cross(u);
    const a = this.g.project(c.clone().add(r)), b = this.g.project(c.clone().add(out));
    let s = [b[0] - a[0], b[1] - a[1]];
    const len = Math.hypot(...s);
    if (len < 45) s = len < 5 ? [0, -45] : s.map(x => x * 45 / len);
    h.s = s; h.len2 = s[0] ** 2 + s[1] ** 2; h.v0 = S.frame ? S.frame.swivel : 0;
  }

  _remember() {
    if (S.pad) this.undo.push({ kind: S.pad.kind, pos: this.g.pad.root.position.toArray(), normal: this.g.pad.normal.toArray(), auto: S.pad.auto });
    if (this.undo.length > 60) this.undo.shift();
  }

  back() {
    const u = this.undo.pop();
    if (u) link.send("pad", u);
    return !!u;
  }

  /** Whatever is held is let go: the picture is about to change under the hand. */
  letGo() { if (this.held) this.up({ pointerId: this.held.pointer }, true); this.px = -1; }

  up(e, lost = false) {
    const h = this.held;
    if (!h || e.pointerId !== h.pointer) return;
    this.held = null;
    try { this.c.releasePointerCapture(e.pointerId); } catch { /* gone */ }
    const quick = performance.now() - h.t0 < CLICK_S * 1000;
    if (h.what === "fist") { if (h.moved) link.send("release"); this.goal = null; }
    if (h.what === "tilt") this.g.tilt.letGo(this.g.pad);
    if (["fist", "tilt", "elbow"].includes(h.what) && !h.moved && quick && !lost) {      // a click meant for the pad behind it
      const hit = this.g.pad.pick(this.ray(h.x0, h.y0));
      if (hit) h.what = "pad", h.uv = hit.uv;
    }
    if (h.what === "fist") { /* let go */ }
    else if (h.what === "tilt" && !h.moved && quick && !lost) this.g.select(true);        // a click on it: the angles as numbers
    else if (h.what === "pad" && !h.moved && !lost) {
      if (quick) {
        const a = this.aimed, uv = a && Math.hypot(h.uv[0] - a.uv[0], h.uv[1] - a.uv[1]) < 0.004 ? a.uv : h.uv;      // the strike that is worked out already
        link.send("strike", { uv }); this.g.landing(uv); bus.emit("did", "hit");
      }
      else this.g.select(true);
    } else if (h.what === "space" && !h.moved) this.g.select(false);
    this.setHot(this.px >= 0 ? this.pick(this.px, this.py) : null);
  }

  wheel(e) {
    e.preventDefault();
    const dy = e.deltaMode === 1 ? e.deltaY * 33 : e.deltaY, h = this.held;
    if (h && (h.what === "fist" || h.what === "pad")) {
      h.c = clamp(h.c + clamp(dy, -400, 400) * NOTCH, -1.5, 1.5);
      h.moved = true;
      this._drag();
      if (h.what === "fist") bus.emit("did", "depth");
    } else if (!h || h.what === "space") {
      const [px, py] = this.xy(e);
      this.g.rig.zoom(Math.exp(clamp(dy, -400, 400) * 0.0011), px - this.g.w / 2, py - this.g.h / 2);
    }
  }
}
const R = new THREE.Raycaster(), N = new THREE.Vector2();
