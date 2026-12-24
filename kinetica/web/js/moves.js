// What a button, a key or a click asks of the arm. Each works at any time: out of a replay, and with no pad up.
import { link } from "./link.js";
import { S, bus, keep, par, lengths } from "./store.js";
import { rad } from "./util.js";

/** Elbow and fist at joint angles (deg), as engine/follow.py: [elbow, and four places round the fist]. */
export function points(deg) {
  const [p, a, r, e] = deg.map(rad), { sin, cos } = Math, [up, fore] = lengths();
  const y = fore * sin(e), z = -up - fore * cos(e), b0 = -sin(r) * y, b1 = cos(r) * y, c2 = sin(a) * b0 + cos(a) * z;
  const f = [cos(a) * b0 - sin(a) * z, cos(p) * b1 - sin(p) * c2, sin(p) * b1 + cos(p) * c2], R = par("geometry.fist_collision_radius") ?? 0;
  return [[sin(a) * up, sin(p) * cos(a) * up, -cos(p) * cos(a) * up], ...[-R, R].flatMap(d => [[f[0], f[1] + d, f[2]], [f[0], f[1], f[2] + d]])];
}

/** There is always something to hit: a pad that was put away comes back. */
export function padBack() { if (S.pad?.kind === "none") { link.send("pad", { kind: S.ui.lastPad || "firm" }); return true; } return false; }

/** One hit or one named punch of a Repeat. A replay on the screen goes on: the arm works behind it. */
export function throwOne(what) { what === "hit" ? link.send("strike") : link.send("punch", { name: what }); }

export function hit() {
  bus.emit("live");
  if (padBack()) return;
  link.send("strike");
  bus.emit("asked", [0, 0]);
  bus.emit("did", "hit");
}

export function punch(p) {
  bus.emit("live");
  padBack();
  bus.emit("punch", { ...p, reach: [p.back, p.hit].flatMap(q => q ? points(q) : []) });
  link.send("punch", { name: p.name });
}

let down = false;
/** Strike: straight at the pad from where the arm is. It pushes for as long as it is held, a tap hits once. */
export function press(on) {
  if (on === down) return;
  if (on) { bus.emit("live"); padBack(); }
  down = on;
  link.send("press", { down: on });
  bus.emit("press", on);
}
link.on("up", () => { if (down) { down = false; bus.emit("press", false); } });      // the server lets go by itself when the line breaks
/** Give a button what its punch does: throw it, or hold it for as long as the button is down. */
export function acts(b, p) {
  if (!p.hold) { b.onclick = () => punch(p); return b; }
  const up = () => press(false);
  b.onpointerdown = e => { if (e.button) return; try { b.setPointerCapture(e.pointerId); } catch { /* it is gone already */ } press(true); };
  b.onpointerup = b.onpointercancel = b.onlostpointercapture = up;
  b.oncontextmenu = e => e.preventDefault();                 // a long touch
  b.onclick = e => { if (!e.detail) punch(p); };             // by the keyboard: a tap
  return b;
}

/** Lock a motor where it stands, or let it go. joint: its name, or "all". on left out: the other way than it is. */
export function lock(joint, on = !(joint in S.locks)) { bus.emit("live"); link.send("lock", { joint, on }); }

/** Every motor back to room temperature, at once. */
export function cool() { link.send("cool"); bus.emit("cooled"); }

export function pose(name) { bus.emit("live"); link.send("pose", { name }); }

export function padKind(kind) {
  if (kind !== "none") keep({ lastPad: kind });
  link.send("pad", { kind });
}
