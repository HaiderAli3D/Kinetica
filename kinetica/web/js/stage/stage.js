// The stage: one live arm, large, that can be taken hold of. Everything drawn in the view starts here.
import * as THREE from "three";
import { link, get } from "../link.js";
import { S, bus, par, JOINTS, NAMES, rangeOf, setWord, swings } from "../store.js";
import { why } from "../why.js";
import { el, put, flip, num, clamp, VU, unitOf, setViewUnit } from "../util.js";
import { Room } from "./room.js";
import { Rig } from "./rig.js";
import { Arm } from "./arm.js";
import { Pad } from "./pad.js";
import { Handles } from "./handles.js";
import { Tilt } from "./tilt.js";
import { Impact } from "./impact.js";
import { Tags } from "./tags.js";
import { Input } from "./input.js";
import { Live } from "./playback.js";
import { viewCube } from "./cube.js";

const NS = "http://www.w3.org/2000/svg";
const FEW = 360;                 // of the design's px: a view narrower than this names only the motor that matters, and gives no hints
const QUIET = 2;                 // s after a hit without a forecast at the pointer: the number there would be taken for the result
const TREMBLE = 6e-4;            // m, and of a quaternion: a standing arm moves by less than that, which nobody sees
const TAKEN = 1.4;               // s: longer than any strike needs from the click to the pad, so its mark need not wait longer

export class Stage {
  constructor(box) {
    this.box = box;
    this.canvas = box.querySelector("#gl");
    this.overlay = box.querySelector("#overlay");
    const r = this.r = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, powerPreference: "high-performance", preserveDrawingBuffer: false });
    r.shadowMap.enabled = true;
    r.shadowMap.type = THREE.PCFShadowMap;
    r.toneMapping = THREE.ACESFilmicToneMapping;
    r.toneMappingExposure = 1.12;
    this.scene = new THREE.Scene();
    this.rig = new Rig();
    this.room = new Room(this.scene, r);
    this.arm = new Arm(this.scene);
    this.pad = new Pad(this.scene);
    this.handles = new Handles(this.scene);
    this.impact = new Impact(this.scene);
    this.live = new Live();
    this.replay = null;
    this.selected = false;
    this.view = null;
    this.cards = {};
    const lines = box.querySelector("#lines");
    this.gap = document.createElementNS(NS, "line");
    this.gap.setAttribute("class", "gap");
    lines.append(this.gap);
    this.tags = new Tags(this.overlay, lines, () => this.select(!this.selected));
    this.saying = el("div.say", { hidden: true });
    this.pop = el("div.pop-force", {}, el("b"), el("span", {}, "N"), el("small"));
    this.toast = el("div.toast");
    // first-run hints, one at a time, each with a line to the thing it speaks of
    this.chips = { fist: el("div.chip", {}, "Drag fist"), hit: el("div.chip", {}, "Click pad to hit"), pad: el("div.chip", {}, "Drag pad to move"), depth: el("div.chip", {}, "Wheel for depth") };
    // what keeps the fist from the hand that holds it, on the line between the two
    this.lag = el("div.lag", { hidden: true }, this.lagText = el("span"), this.lagWord = el("span.word", { hidden: true }));
    this.lead = document.createElementNS(NS, "line");
    this.lead.setAttribute("class", "lead");
    lines.append(this.lead);
    this.tilt = new Tilt(this.scene, this.overlay);
    this.aimTag = el("div.aim-tag", { hidden: true }, el("p", {}, this.aimText = el("b"), this.aimDepth = el("span")), el("p", {}, this.aimRange = el("span")));
    this.overlay.append(this.saying, this.lag, this.aimTag, this.pop, this.toast, ...Object.values(this.chips));
    this.turnCube = viewCube(this.rig, box);
    this.input = new Input(this);
    this.level = 0; this.slow = 0; this.times = [];
    this.last = performance.now() / 1000;
    this.wasContact = false;
    this.hitT = -9;                                          // s, of the arm's or the replay's own clock: the last blow that was shown
    this.moved = true;
    new ResizeObserver(() => this.resize()).observe(box);
    bus.on("sized", () => { if (this.big) this.resize(); });
    bus.on("zoom", () => this.resize());
    bus.on("tab", () => { this.popAt = -9; for (const n of [this.pop, this.toast]) n.classList.remove("on"); });       // they stood where something was in the other view
    this.resize();

    link.on("frame", f => this.live.push(f, performance.now() / 1000));
    link.on("speed", m => this.live.setRate(m.value));
    // a punch button brings the pad to where that punch lands: the picture follows, start pose and all
    link.on("sent", type => { if (["strike", "goal", "pose", "jog", "reset"].includes(type)) this.rig.more = []; if (["goal", "pose", "jog", "reset", "punch"].includes(type)) this.mark = null; });
    bus.on("punch", p => { this.rig.more = S.pad?.auto ? p.reach || [] : []; this.padMoves = true; });
    this.impact.prepare();
    link.on("scene", () => this.load());
    link.on("fist", m => { this.arm.fist(m.fist); this.moved = true; });
    link.on("event", ({ event: e }) => {
      if (this.replay) return;
      if (e.type === "miss") { this.mark = null; this.tell(e.text, this.pad.root.position); }
      else if (e.type === "soft") this.tell(e.text, this.pad.root.position);
      else if (e.type === "blocked") this.tell(e.text, new THREE.Vector3().fromArray(this.view?.fist || [0, 0, 0]));
    });
    bus.on("did", k => this._did(k));
    bus.on("asked", uv => this.landing(uv));
    requestAnimationFrame(() => this.tick());
  }

  async load() {
    const sc = await get("/api/scene");
    this.sceneNames = sc.bodies.map(b => b.name);
    S.joints = sc.joints; bus.emit("joints");
    await this.arm.load(sc);
    this.pad.setScene(sc);
    this.room.setFloor(this.arm.floorZ);
    this.rig.floor = this.pad.floor = this.arm.floorZ;
    this.moved = true;
    if (!this.ready) await this.warm();
    this.ready = true;
  }

  /** Draw once everything that comes up later, so that the first grab and the first hit find it ready. */
  async warm() {
    const all = [];
    this.scene.traverse(o => { if (!o.visible) { all.push(o); o.visible = true; } if (o.frustumCulled) { all.push([o]); o.frustumCulled = false; } });
    for (const far of [true, false]) {
      this.pad.mat.transparent = far; this.pad.mat.needsUpdate = true;
      await this.r.compileAsync(this.scene, this.rig.camera);
      this.room.before(this.rig.camera, [], true);
      this.r.render(this.scene, this.rig.camera);
    }
    for (const o of all) if (Array.isArray(o)) o[0].frustumCulled = true; else o.visible = false;
  }

  // ------------------------------------------------------------------ size and measure
  resize() {
    const s = this.shot, w = this.w = s ? s.w : Math.max(this.box.clientWidth, 50), h = this.h = s ? s.h : Math.max(this.box.clientHeight, 50);
    setViewUnit(unitOf(this.overlay));
    this.few = !s && w < VU(FEW);
    const most = [2, 1.25, 1][this.level];
    // While a border is dragged the size changes with every picture, and a canvas of another size costs the browser 20 ms.
    // So the canvas is made as large as the window once, and the picture is drawn into the part of it that shows
    const moving = !s && document.documentElement.classList.contains("sizing"), was = this.big, big = this.big = moving ? was || { w: innerWidth, h: innerHeight } : null;
    if (big !== was || !big) {
      this.canvas.style.width = big ? big.w + "px" : ""; this.canvas.style.height = big ? big.h + "px" : "";
      this.r.setPixelRatio(s ? 1 : Math.min(devicePixelRatio, most, 3200 / (big || this).w));
      this.r.setSize((big || this).w, (big || this).h, false);
    }
    if (big) this.r.setViewport(0, big.h - h, w, h);
    this.rig.resize(w, h);
    if (!moving) this.room.resize(w, h);                    // the reflection too keeps its size until the drag is over
    this.room.backdropSize(w, h, big ? big.h - h : 0);
    this.sizedAt = performance.now() / 1000;
    if (this.ready) this.draw();
  }

  /** World to pixels of the stage. The third number is the distance in front of the camera. */
  project(p) {
    const v = A.set(p.x ?? p[0], p.y ?? p[1], p.z ?? p[2]).applyMatrix4(this.rig.camera.matrixWorldInverse), z = -v.z;
    v.applyMatrix4(this.rig.camera.projectionMatrix);
    return [(v.x + 1) / 2 * this.w, (1 - v.y) / 2 * this.h, z];
  }

  pxPerM(p) { return 1 / this.rig.scaleAt(Math.max(this.project(p)[2], 0.1)); }

  /** Pictures for a file: w by h pixels whatever the window is like, without handles, seen from the side the eye is on
      now and framed so that all of it fits. free: px kept clear for words {top, low, side}. The stage shows the same
      picture, whole, while it lasts. Returns what puts everything back: the camera, and the replay or the live arm. */
  studio(w, h, free) {
    const g = this.rig, R = this.replay, kept = { now: { ...g.now }, want: { ...g.want }, view: { ...g.view }, isHome: g.isHome, left: g.left, right: g.right, more: g.more };
    const was = R && { t: R.t, playing: R.playing, rate: R.rate }, key = this.padKey;
    this.shot = { w, h };
    Object.assign(g, { left: 0, right: 0, free, view: g.isHome ? g.view : { az: g.now.az, el: g.now.el }, isHome: true });
    this.frame([]);
    this.input.px = -1; this.input.setHot(null);
    this.box.classList.add("studio");
    this.resize();
    return () => {
      const mine = this.replay && this.replay !== R;         // still in the replay that was filmed: nobody asked for anything else
      this.shot = g.free = null;
      this.box.classList.remove("studio");
      if (mine && R) { this.play(R); Object.assign(R, was); } else if (mine) this.toLive();
      Object.assign(g, kept);
      this.resize();
      Object.assign(g, { now: kept.now, want: kept.want });
      this.padKey = key; this.padMoves = false;
      this.moved = true;
    };
  }

  /** In studio(): keep these places (m) in the picture too. */
  frame(points) { this.rig.more = points; this.padKey = null; this.padMoves = true; }

  // ------------------------------------------------------------------ what others ask for
  select(on) {
    if (this.selected === on) return;
    this.selected = on;
    bus.emit("pad-selected", on);
  }

  /** A card over the view, by its name: at {x, w, W} px, null: gone. One that stands at a side of the view has that side to
      itself, as long as enough is left for the arm. */
  beside(name, at) {
    this.cards[name] = at;
    let left = 0, right = 0;
    for (const c of Object.values(this.cards)) if (c) { const mid = (c.x + c.w / 2) / c.W; if (mid < 0.3) left = Math.max(left, c.x + c.w); else if (mid > 0.7) right = Math.max(right, c.W - c.x); }
    if (this.box.clientWidth - left - right < 420) left = right = 0;
    this.dock(left, "left"); this.dock(right, "right");
  }

  /** px at that side of the picture are taken by a panel: the arm and the pad move over. */
  dock(px, side = "left") { if (this.rig[side] === px) return; this.rig[side] = px; if (this.rig.isHome) this.rig.ease(); }

  toLive() { if (this.replay) { this.replay = null; this.view = this.live.at(performance.now() / 1000) || this.view; bus.emit("replay", null); } }

  play(replay) { this.replay = replay; this.wasContact = false; this.hitT = -9; this.input.goal = null; bus.emit("replay", replay); }

  say(text, x, y) {
    put(this.saying, text);
    this.saying.hidden = false;
    this.saying.style.transform = `translate(${x + 20}px, ${y + 20}px)`;
    clearTimeout(this.sayT);
    this.sayT = setTimeout(() => { this.saying.hidden = true; }, 700);
  }

  /** A short word at a place, gone after a second and a half. */
  tell(text, at) {
    const [x, y] = this.project(at);
    this.toast.textContent = text;
    this.toast.style.left = clamp(x, 90, this.w - 90) + "px";
    this.toast.style.top = clamp(y - 70, 20, this.h - 60) + "px";
    this.toast.classList.remove("on"); void this.toast.offsetWidth; this.toast.classList.add("on");
  }

  /** A strike at this spot has been asked for: its mark stands there from the click until the fist is there. */
  landing(uv) { if (this.pad.kind !== "none") this.mark = { uv, t: performance.now() / 1000 }; }

  /** The number, where the eyes are, with the stopping distance that belongs to it. */
  popForce(hit) {
    const p = this.project(this.pad.root.position);
    this.pop.firstChild.textContent = num(hit.force);
    this.pop.lastChild.textContent = `in ${num(hit.depth * 1000)} mm`;
    let x = clamp(p[0], VU(110), this.w - VU(110)), y = p[1] - this.pxPerM(this.pad.root.position) * 0.2 - VU(40);
    const b = this.tilt.on && this.tilt.box;                 // over the tilt handle, not on it
    if (b && Math.abs((b.x0 + b.x1) / 2 - p[0]) < VU(190)) y = Math.min(y, b.y0 - VU(26));
    y = clamp(y, VU(this.replay ? 96 : 48), this.h - VU(70));
    if (b && y > b.y0 - VU(24) && y < b.y1 + VU(24) && x > b.x0 - VU(115) && x < b.x1 + VU(115)) {       // no room over it: beside it
      const mid = (b.x0 + b.x1) / 2, right = b.x1 + VU(118), left = b.x0 - VU(118);
      x = mid <= p[0] && right < this.w - VU(110) ? right : Math.max(left, VU(110));
    }
    // clear of what lies over the view: under it at the top, over it at the bottom
    for (const o of this.covers(performance.now() / 1000)) if (x + VU(105) > o.x0 && x - VU(105) < o.x1 && y + VU(24) > o.y0 && y - VU(24) < o.y1) y = (o.y0 + o.y1) / 2 < this.h / 2 ? o.y1 + VU(28) : o.y0 - VU(28);
    this.pop.style.left = x + "px";
    this.pop.style.top = y + "px";
    this.pop.classList.remove("on"); void this.pop.offsetWidth; this.pop.classList.add("on");
    this.popAt = performance.now() / 1000;
  }

  _did(k) {
    if (S.ui["done." + k]) return;
    bus.emit("chip-done", k);
    this.chips[k].classList.add("gone");
  }

  /** The hint to show now: the first of the three not done yet. */
  hint() { return this.replay || this.few || S.frame?.strike === "press" ? null : (this.input.held?.what === "fist" && this.input.held.moved ? ["depth"] : ["fist", "hit", "pad"]).find(k => this.chips[k].isConnected && !S.ui["done." + k]); }

  hideChips(ui) { for (const k in this.chips) if (ui["done." + k]) this.chips[k].remove(); }

  // ------------------------------------------------------------------ every picture
  tick() {
    requestAnimationFrame(() => this.tick());
    const now = performance.now() / 1000, dt = Math.min(now - this.last, 0.1);
    this.last = now;
    this.pace(dt);
    this.step(now, dt);
    // nothing moves: a picture now and then is enough, and the computer stays cool
    if (this.changed(now)) this.awake = now + 0.6;
    if (now - this.sizedAt < 0.03 && document.documentElement.classList.contains("sizing")) return;      // resize() has just drawn it
    if (now < (this.awake || 0) || now - (this.drawn || 0) > 0.25) { this.drawn = now; this.draw(); }
  }

  changed(now) {
    const v = this.view, r = this.rig;
    if (!v || !this.ready) return true;
    let d = Math.abs(v.depth - (this.was?.depth || 0));
    const b = v.bodies, w = this.was?.bodies;
    if (!w || w.length !== b.length) d = 1; else for (let i = 0; i < b.length; i++) d = Math.max(d, Math.abs(b[i] - w[i]));
    const p = this.pad.root, key = `${p.position.x},${p.position.y},${p.position.z},${p.quaternion.x},${p.quaternion.y},${p.quaternion.z}|${this.pad.kind}|${this.input.px},${this.input.py}|${!!this.input.held}|${this.selected}|${this.input.hot?.what}|${this.moved}`;
    let c = 0;
    for (const k in r.now) c = Math.max(c, Math.abs(r.now[k] - r.want[k]));
    const yes = d > TREMBLE || !!this.mark || c > 2e-4 || key !== this.was?.key || this.impact.age < 0.6 || !!this.onDraw || v.winding.some((t, i) => Math.abs(t - (this.was?.winding[i] ?? 0)) > 0.4);
    if (yes) { this.was = { bodies: b.slice(), depth: v.depth, winding: [...v.winding], key }; this.moved = false; }
    return yes;
  }

  /** Falls back in quality before it falls back in smoothness. */
  pace(dt) {
    if (document.hidden || !this.ready || this.shot) return;
    this.times.push(dt);
    if (this.times.length < 90) return;
    const mid = this.times.sort((a, b) => a - b)[45];
    this.frameTime = mid;
    this.times = [];
    this.slow = mid > 0.024 && mid < 0.09 ? this.slow + 1 : 0;
    if (this.slow >= 2 && this.level < 2) {
      this.level++; this.slow = 0;
      this.room.floorU.mirrorOn.value = this.level < 2 ? 1 : 0;
      this.room.key.shadow.mapSize.setScalar(1024); this.room.key.shadow.map?.dispose(); this.room.key.shadow.map = null;
      this.resize();
    }
  }

  step(now, dt) {
    if (this.replay) this.replay.step(dt);
    const v = this.view = this.replay ? this.replay.at() : this.live.at(now);
    if (!v || !this.ready) return;
    v.names = link.tables.limiters;
    S.view = v;
    const names = this.replay ? this.replay.d.bodies : this.sceneNames;
    this.arm.pose(v.bodies, names);
    this.arm.heat(v.winding, JOINTS);
    const L = !this.replay && this.input.local;
    this.pad.place(L ? L.pos : v.pad_pos, L ? L.normal : v.pad_normal, v.pad_kind, v.bodies, names, !this.replay && !!S.frame?.tooFar, this.rig.camera.position);
    this.follow(v, L);
    this.pad.dent(v.depth, v.fist, dt * (this.replay ? this.replay.rate : S.speed));

    this.rig.step(dt);
    this.rig.camera.updateMatrixWorld();
    this.input.step(now);
    const { hot, held, goal } = this.input, what = held?.what || hot?.what;
    this.arm.light(what === "fist", dt);
    this.pad.light(what === "pad", dt);
    this.showReach(held);
    this.handles.update(dt, { fist: v.fist, elbow: v.elbow, hot: what, held, goal: held?.what === "fist" ? goal : null });
    this.handles.root.visible = !this.shot; this.handles.ring.visible = swings();
    // a bag hangs upright, so there is nothing to lean
    this.tilt.step(dt, now, this, v.live && !this.shot && v.pad_kind !== "none" && v.pad_kind !== "bag", what === "tilt");
    this.ahead_(held, goal);
    if (this.mark) {
      if (now - this.mark.t < TAKEN / S.speed && !(v.contact && now - this.mark.t > 0.04)) this.pad.showAim(this.mark.uv, now - this.mark.t); else { this.mark = null; this.pad.showAim(what === "pad" && !held ? this.input.hot?.uv : null); }
    }

    // a hit
    if (v.contact && !this.wasContact) { this.hitSpeed = v.speed; this.touchAt = now; }
    // a fist that comes off the pad and touches it again a moment later has not hit it twice
    const again = v.t - this.hitT < 0.25 && v.t >= this.hitT;
    if (v.contact && !again && (!this.wasContact || this.soft) && this.replay?.playing !== false && (v.force > 60 || this.hitSpeed > 1.2)) {
      this.hitT = v.t;
      const size = clamp(((this.hitSpeed || v.speed) - 0.6) / 7, 0.06, 1);
      this.impact.go(this.pad.point([this.pad.dentU.dent.value.x, this.pad.dentU.dent.value.y], B), this.pad.normal, this.pad.root.quaternion, size);
      if (S.ui.kick !== false && size > 0.2) this.rig.kick(C.copy(this.pad.normal).negate(), 0.016 * size);
      this.soft = false;
      if (this.replay) this.popForce(this.replay.hit);
    } else if (v.contact && !this.wasContact) this.soft = true;
    if (!v.contact) this.soft = false;
    this.wasContact = v.contact;
    this.impact.step(dt);
    this.over(now, dt, v, held, goal);
    this.turnCube();
    bus.emit("step", { now, dt, v });
  }

  /** While the fist is dragged in front of the pad: the spot of the face that lies straight ahead of it, which is where it will land. */
  ahead_(held, goal) {
    const g = held?.what === "fist" && held.moved && this.pad.kind !== "none" ? goal : null, r = g && C.copy(g).sub(this.pad.root.position), out = g ? r.dot(this.pad.normal) : 0;
    const uv = g && out > -0.02 && out < 0.6 ? [r.dot(this.pad.a1), r.dot(this.pad.a2)] : null, on = uv && Math.max(Math.abs(uv[0]), Math.abs(uv[1])) < this.pad.half;
    if (on) this.pad.showAim(uv); else if (this.aimedAt) this.pad.showAim(null);
    this.aimedAt = !!on;
  }

  /** The camera keeps the pad in the picture, unless a hand is moving something or has moved the camera. */
  follow(v, local) {
    if (local || this.input.held) return;
    const p = this.pad.root.position, n = this.pad.normal, key = `${v.pad_kind}|${[p.x, p.y, p.z, n.x, n.y, n.z].map(x => x.toFixed(3))}|${this.rig.more.length}`;
    if (key === this.padKey) return;
    const h = this.pad.half, deep = v.pad_kind === "bag" ? 0 : -0.1, out = [];
    for (const a of [-h, h]) for (const b of [-h, h]) for (const d of [0, deep]) out.push(C.copy(p).addScaledVector(this.pad.a1, a).addScaledVector(this.pad.a2, b).addScaledVector(n, d).toArray());
    this.rig.look2pad(v.pad_kind === "none" ? [] : out, n.z, this.padMoves || this.padKey === undefined);
    if ((this.padKey === undefined || this.shot) && this.rig.isHome) this.rig.now = { ...this.rig.want };
    this.padKey = key;
    this.padMoves = false;
  }

  /** While the fist or the pad is dragged: how far the fist can go in that plane. */
  showReach(held) {
    const on = held?.moved && (held.what === "fist" || held.what === "pad") && S.reach && this.pad.kind !== "bag";
    if (!on) return this.handles.showReach(null);
    // the pad's face stands a fist's radius further out than the fist that touches it
    this.handles.showReach(held.n, held.c, held.what === "pad" ? D.copy(this.pad.normal).multiplyScalar(-this.arm.fistR) : D.set(0, 0, 0), S.reach);
  }

  /** Tags, gap line and first-run chips, over the picture. */
  over(now, dt, v, held, goal) {
    const fist = this.project(v.fist), ppm = this.pxPerM(v.fist);
    const motors = JOINTS.map(j => { const p = this.arm.motorPos(j, B); return p ? (q => [q[0], q[1], q[2] <= 0])(this.project(p)) : [0, 0, true]; });
    const c = this.pad.root.position, corners = [];
    const deep = v.pad_kind === "bag" ? [0] : [0, -0.1];
    for (const a of [-1, 1]) for (const b of [-1, 1]) for (const d of deep) {
      corners.push(this.project(C.copy(c).addScaledVector(this.pad.a1, a * this.pad.half).addScaledVector(this.pad.a2, b * this.pad.half).addScaledVector(this.pad.normal, d)));
    }
    const X = corners.map(p => p[0]), Y = corners.map(p => p[1]);
    const pad = { x0: Math.min(...X), x1: Math.max(...X), y0: Math.min(...Y), y1: Math.max(...Y) };
    const keep = [...this.covers(now)], hint = this.hint(), mid = (pad.x0 + pad.x1) / 2;
    const T = this.tilt.on && this.tilt.box, low = T && T.x1 > mid - VU(85) && T.x0 < mid + VU(85) && T.y1 > pad.y1 ? T.y1 + VU(22) : pad.y1 + VU(40);      // under the tilt handle, where that hangs down
    const at = { fist: [fist[0], fist[1] - ppm * 0.07 - VU(44), fist[0], fist[1] - ppm * 0.055], hit: [mid, low, mid, pad.y1 - VU(6)], pad: [mid, low, mid, pad.y1 - VU(6)], depth: [fist[0], fist[1] + ppm * 0.07 + VU(34), fist[0], fist[1] + ppm * 0.055] };
    for (const k in this.chips) if (this.chips[k].isConnected) flip(this.chips[k], "off", k !== hint);
    this.lead.style.display = hint ? "" : "none";
    if (hint) {
      let [x, y, tx, ty] = at[hint];
      const half = this.chips[hint].offsetWidth / 2 + 4;
      x = clamp(x, half, this.w - half); y = clamp(y, VU(16), this.h - VU(16));
      this.chips[hint].style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, -50%)`;
      for (const [k, q] of [["x1", x], ["y1", y + (ty > y ? VU(13) : -VU(13))], ["x2", tx], ["y2", ty]]) this.lead.setAttribute(k, q.toFixed(1));
      keep.push({ x0: x - VU(80), x1: x + VU(80), y0: y - VU(16), y1: y + VU(16) });
    }
    if (now - (this.popAt || -9) < 1.5) { const x = parseFloat(this.pop.style.left), y = parseFloat(this.pop.style.top); keep.push({ x0: x - VU(120), x1: x + VU(120), y0: y - VU(40), y1: y + VU(40) }); }
    this.forecast(now, held);
    if (this.tilt.on && this.tilt.box) keep.push(this.tilt.box);
    const under = this.w < 560 && this.tilt.on && this.tilt.px[1] < (pad.y0 + pad.y1) / 2;      // in a small view there is no room for both over the pad
    const post = [par("geometry.post_x") ?? 0, par("geometry.post_y") ?? 0];
    const bones = [[this.project(ZERO), this.project(v.elbow)], [this.project(v.elbow), fist], [this.project([...post, 0.1]), this.project([...post, this.room.z])]];
    this.tags.step(dt, now, v, { near: Math.max(VU(58), this.pxPerM([0, 0, 0]) * 0.068 + VU(16)), motors, fist: [fist[0], fist[1], ppm * 0.075 + 4], pad, padTag: [(pad.x0 + pad.x1) / 2, under ? pad.y1 - 6 : pad.y0 + 6], bones, keep, few: this.few, far: this.pad.far }, [this.w, this.h], held || v.speed > 0.5);
    put(this.tags.padText, v.pad_kind === "none" ? "No pad" : this.pad.far ? "Out of reach" : S.kinds.find(k => k.name === v.pad_kind)?.label || "Pad");
    flip(this.tags.pad.node, "on", this.selected);
    // the number of a hit comes up there: out of the way from the start of a punch
    const away = now - (this.popAt || -9) < 1.4 || v.state === "strike" || held?.what === "tilt" || !!this.replay;
    flip(this.tags.pad.node, "away", away);
    this.tags.pad.line.style.opacity = this.tags.pad.dot.style.opacity = away ? 0 : 1;

    // how far the fist falls short of the hand
    const to = held?.what === "fist" && goal ? goal : null, f = S.frame;
    const end = to || (!this.replay && f && f.far && f.state === "follow" ? C.fromArray(f.goal) : null);
    const show = end && Math.hypot(end.x - v.fist[0], end.y - v.fist[1], end.z - v.fist[2]) > 0.03;
    this.gap.style.display = show ? "" : "none";
    this._lag(now, show && to, fist);
    if (show) {
      const [x, y] = this.project(end);
      for (const [k, q] of [["x1", fist[0]], ["y1", fist[1]], ["x2", x], ["y2", y]]) this.gap.setAttribute(k, q.toFixed(1));
    }

  }

  /** A hand that is ahead of the fist is told why, once it has been for a moment: beyond the arm's reach, or the joint that is at a limit. */
  _lag(now, to, fist) {
    const far = to && to.length() > S.reach, W = to && !far ? why() : null, on = to && (far || W.joint) && Math.hypot(to.x - this.view.fist[0], to.y - this.view.fist[1], to.z - this.view.fist[2]) > (far ? 0.03 : 0.08);
    if (on) this.lagT ??= now; else if (now - (this.lagSeen || 0) > 0.25) this.lagT = undefined;
    if (on) this.lagSeen = now;
    const up = this.lagT !== undefined && now - this.lagT > 0.15 && !!to;
    if (this.lag.hidden === up) this.lag.hidden = !up;
    if (!up) return;
    if (on) { put(this.lagText, far ? "Out of reach" : NAMES[W.joint]); this.lagWord.hidden = far; if (!far) setWord(this.lagWord, W.limiter); }
    const [x, y] = this.project(to), w = this.lag.offsetWidth;
    this.lag.style.transform = `translate(${clamp((x + fist[0]) / 2 - w / 2, 4, this.w - w - 4).toFixed(1)}px, ${clamp((y + fist[1]) / 2 - VU(34), 4, this.h - 40).toFixed(1)}px)`;
  }

  /** What a click where the pointer rests is worked out to give. Never while a hit is on or just over. */
  forecast(now, held) {
    const f = S.frame, I = this.input, say = !held && !this.replay && I.hot?.what === "pad" && f && f.state === "follow" && !f.contact && now - (this.touchAt || -9) > QUIET
      && I.aimed && f.ack >= I.aimed.n && Number.isFinite(f.aim_force);
    if (this.aimTag.hidden === !!say) this.aimTag.hidden = !say;
    if (!say) return;
    put(this.aimText, `Click: about ${num(Math.round(f.aim_force / 10) * 10)} N`); put(this.aimDepth, `in ${num(f.aim_depth * 1000)} mm`);
    put(this.aimRange, f.swinging ? "unsure, bag swings" : rangeOf(f.aim_low, f.aim_high));
    // beside the pointer, on the side where there is room for it
    const w = this.aimTag.offsetWidth, x = I.px + VU(18) + w > this.w - 4 ? I.px - VU(18) - w : I.px + VU(18);
    this.aimTag.style.transform = `translate(${Math.max(x, 4).toFixed(1)}px, ${clamp(I.py - VU(40), 4, this.h - 60).toFixed(1)}px)`;
  }

  /** The panels that lie over the view: no tag goes under one. */
  covers(now) {
    if (now - (this.coversAt || -9) > 0.25) {
      this.coversAt = now;
      const q = this.box.getBoundingClientRect();
      this.keepOut = [...document.querySelectorAll("#hud > *, .viewbox, .power-pop")].filter(n => !n.hidden).map(n => n.getBoundingClientRect())
        .map(r => ({ x0: r.left - q.left, x1: r.right - q.left, y0: r.top - q.top, y1: r.bottom - q.top }));
    }
    return this.keepOut;
  }

  draw() {
    if (!this.ready) return;
    const h = this.handles;
    this.room.before(this.rig.camera, [h.root, this.tilt.stick, this.tilt.link, this.impact.ring, this.pad.aim, this.pad.ghost, ...this.arm.glows], true);
    this.r.render(this.scene, this.rig.camera);
    // a few pictures nobody sees: what the first hit brings up is in them, and the first of each costs a tenth of a second
    if (!this.box.classList.contains("up") && (this.unseen = (this.unseen || 0) + 1) > 6) requestAnimationFrame(() => this.box.classList.add("up"));
    this.onDraw?.();
  }
}
const A = new THREE.Vector3(), B = new THREE.Vector3(), C = new THREE.Vector3(), D = new THREE.Vector3(), ZERO = [0, 0, 0];
