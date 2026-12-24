// A tag on each motor and on the pad, joined to it by a line. Tags keep clear of each other, of the fist,
// of the pad and of the edges, and stay where they are unless something is in the way.
import * as THREE from "three";
import { el, put, num, clamp, flip, svg, VU } from "../util.js";
import { S, bus, JOINTS, NAMES, PADLOCK, setWord } from "../store.js";
import { heatColor } from "./arm.js";
import { why } from "../why.js";

const NS = "http://www.w3.org/2000/svg";
const HOLD = 0.2;            // s, the small mark of a joint that is at a limit too
const RINGS = [[1, 1], [1.4, 1.15], [1.9, 1.5]];
const DIRS = Array.from({ length: 16 }, (_, i) => [Math.cos(i * Math.PI / 8), Math.sin(i * Math.PI / 8)]);

class Tag {
  constructor(id, box, lines, node) {
    this.id = id; this.node = node;
    this.line = document.createElementNS(NS, "line");
    this.dot = document.createElementNS(NS, "circle");
    this.dot.setAttribute("r", 2.5);
    lines.append(this.line, this.dot);
    box.append(node);
    this.off = null; this.goal = null; this.w = 110; this.h = 24;
  }

  show(on) {
    if (this.on === on) return;
    this.on = on;
    for (const n of [this.node, this.line, this.dot]) n.style.display = on ? "" : "none";
  }
}

const over = (a, b, m) => Math.max(0, Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0) + m) * Math.max(0, Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0) + m);

export class Tags {
  constructor(box, lines, onPad) {
    this.t = JOINTS.map(j => {
      const name = el("span.n", {}, NAMES[j]), temp = el("span.t"), word = el("span.word"), over = el("span.word.hot", { title: "Hotter than the motor survives" }, "OVER LIMIT");
      const dot = el("i.heat"), also = el("i.also", { title: "At a limit too" }), held = el("i.padlock", { title: "Locked", hidden: true }, svg(PADLOCK.on)), t = new Tag(j, box, lines, el("button.tag", { type: "button", tabIndex: -1, title: "Motor details", onclick: () => bus.emit("open-tab", "arm") }, dot, name, held, temp, also, over, word));
      setWord(word, "torque");                               // shown while the window loads, so that the first real one costs nothing
      dot.style.background = `var(--${j})`;
      t.line.style.stroke = t.dot.style.fill = `var(--${j})`;
      return Object.assign(t, { temp, word, over, held, seen: -9 });
    });
    this.padText = el("span.n");
    this.pad = new Tag("pad", box, lines, el("button.tag.padtag", { type: "button", onclick: onPad, title: "The pad in numbers: X, Y, Z in mm, tilt and turn in degrees" }, this.padText, el("span.t", {}, "Edit position, angle")));
    this.color = new THREE.Color();
    this.measured = 0;
    const locks = () => JOINTS.forEach((j, i) => { this.t[i].held.hidden = !(j in S.locks); flip(this.t[i].node, "locked", j in S.locks); this.measured = 0; });
    bus.on("locks", locks); locks();
    bus.on("cooled", () => { for (const t of this.t) { t.temp.classList.remove("cooled"); void t.temp.offsetWidth; t.temp.classList.add("cooled"); } });
  }

  /** p: {near: px from a motor to outside its housing, motors: [[x, y, behind]], fist: [x, y, r], pad: {x0..y1, x, y}, bones: [[x, y], ...], few: only what matters now, far: the pad is out of reach}, in pixels. */
  step(dt, now, view, p, size, busy) {
    const W = view.live ? why() : { joint: JOINTS[view.limited] ?? null, limiter: view.names[view.limiter[view.limited] ?? 0] };
    JOINTS.forEach((j, i) => {
      const t = this.t[i], T = view.winding[i];
      put(t.temp, num(T) + " \u00b0C");
      const css = T > 62 ? "#" + heatColor(T, this.color).getHexString() : "";
      if (t.css !== css) { t.css = css; t.temp.style.color = css && `color-mix(in srgb, ${css} 72%, white)`; }
      if (view.limiter[i]) t.seen = now;
      // one joint is named, with its reason. Others at a limit get a small mark
      const named = W.joint === j, key = `${named ? W.limiter : now - t.seen < HOLD ? "also" : ""}|${T > S.heat.fault[j]}`;
      if (key !== t.key) {
        t.key = key;
        t.word.hidden = !named;
        if (named) setWord(t.word, W.limiter);
        flip(t.node, "limited", !named && now - t.seen < HOLD);
        t.over.hidden = !(T > S.heat.fault[j]);
        flip(t.node, "over", T > S.heat.fault[j]);
        t.vis = 0;
      }
    });
    const all = [...this.t, this.pad];
    if (now - this.measured > 1) { this.measured = now; for (const t of all) t.vis = 0; }
    // room is kept for a limiter word, so a tag does not have to move when one appears. A small view has none to keep
    const spare = size[0] < VU(560) ? 0 : VU(184);
    for (const t of all) if (!t.vis) { t.vis = t.node.offsetWidth || 100; t.h = t.node.offsetHeight || 24; t.w = Math.max(t.vis, t.word ? spare : 0); }

    const blocks = [];
    const [fx, fy, fr] = p.fist;
    blocks.push({ x0: fx - fr, x1: fx + fr, y0: fy - fr, y1: fy + fr, k: 6 });
    if (p.pad) blocks.push({ ...p.pad, k: 1.6 });
    for (const b of p.keep || []) blocks.push({ ...b, k: 16 });
    p.motors.forEach(([x, y]) => blocks.push({ x0: x - 24, x1: x + 24, y0: y - 22, y1: y + 22, k: 1.6 }));
    const placed = [], drawn = [];
    all.forEach((t, i) => {
      const a = i < 4 ? p.motors[i] : p.padTag;
      const quiet = p.few && (i < 4 ? t.word.hidden && t.over.hidden : !p.far);      // no room for what is only a name
      if (!a || quiet || a[2] || a[0] < 4 || a[1] < 4 || a[0] > size[0] - 4 || a[1] > size[1] - 4) { t.show(false); t.off = null; return; }      // out of the picture: no tag piles up at the edge
      t.show(true);
      const [ax, ay] = a;
      const boxAt = (dx, dy) => ({ x0: ax + dx - t.w / 2, x1: ax + dx + t.w / 2, y0: ay + dy - t.h / 2, y1: ay + dy + t.h / 2 });
      const cost = (dx, dy, far) => {
        const b = boxAt(dx, dy);
        let c = far * 260;
        for (const o of blocks) c += over(b, o, 8) * o.k;
        for (const o of placed) c += over(b, o, 7) * 9;
        for (const [q, r] of p.bones) c += nearLine(q, r, b) * 900;
        c += (Math.max(0, 8 - b.x0) + Math.max(0, b.x1 - size[0] + 8) + Math.max(0, 8 - b.y0) + Math.max(0, b.y1 - size[1] + 8)) * 150;
        for (const o of placed) if (cross(ax, ay, ax + dx, ay + dy, o.ax, o.ay, o.lx, o.ly)) c += 1500;
        return c;
      };
      let best = null;
      if (t.goal) { const c = cost(...t.goal); best = [c * 0.55 - 220, t.goal]; }
      if (!t.goal || best[0] > 0 && !busy || best[0] > 1200) {
        for (const [ring, far] of RINGS) {
          const r = ring * p.near;
          for (const [cx, cy] of DIRS) {
            const g = [cx * (r + t.w * 0.38 * Math.abs(cx)), cy * r * 0.86, far], c = cost(...g);
            if (!best || c < best[0]) best = [c, g];
          }
        }
        t.goal = best[1];
      }
      const s = t.off ? 1 - Math.exp(-dt * 11) : 1;
      t.off = t.off || [t.goal[0], t.goal[1]];
      t.off[0] += (t.goal[0] - t.off[0]) * s; t.off[1] += (t.goal[1] - t.off[1]) * s;
      const x = clamp(ax + t.off[0], t.w / 2 + 6, size[0] - t.w / 2 - 6), y = clamp(ay + t.off[1], t.h / 2 + 6, size[1] - t.h / 2 - 6);
      // the free room is on the side away from the motor
      const side = clamp((ax - x) / 40, -1, 1);
      drawn.push({ t, ax, ay, x: x + side * (t.w - t.vis) / 2, y });
      const g = boxAt(t.goal[0], t.goal[1]);
      placed.push({ ...g, ax, ay, lx: ax + t.goal[0], ly: ay + t.goal[1] });
    });
    this.apart(drawn, p.fist, size);
    for (const { t, ax, ay, x, y } of drawn) {
      t.node.style.transform = `translate(${(x - t.vis / 2).toFixed(1)}px, ${(y - t.h / 2).toFixed(1)}px)`;
      // the line ends at the tag's edge
      const dx = ax - x, dy = ay - y, k = Math.min(t.vis / 2 / Math.max(Math.abs(dx), 1e-6), t.h / 2 / Math.max(Math.abs(dy), 1e-6)), hide = k >= 1;
      for (const [n, v] of [["x1", ax], ["y1", ay], ["x2", hide ? ax : x + dx * k], ["y2", hide ? ay : y + dy * k]]) t.line.setAttribute(n, v.toFixed(1));
      t.dot.setAttribute("cx", ax.toFixed(1)); t.dot.setAttribute("cy", ay.toFixed(1));
    }
  }

  /** On their way to a new place tags can meet each other or the fist: whatever still overlaps is moved aside at once. */
  apart(list, [fx, fy, fr], size) {
    for (let n = 0; n < 4; n++) {
      let hit = false;
      for (let i = 0; i < list.length; i++) {
        const b = list[i], w = b.t.vis / 2, h = b.t.h / 2;
        if (Math.abs(b.x - fx) < w + fr * 0.85 && Math.abs(b.y - fy) < h + fr * 0.85) { b.y = b.y < fy ? fy - h - fr * 0.85 - 1 : fy + h + fr * 0.85 + 1; hit = true; }
        for (let k = 0; k < i; k++) {
          const a = list[k], over = h + a.t.h / 2 + 3 - Math.abs(b.y - a.y);
          if (over > 0 && Math.abs(b.x - a.x) < w + a.t.vis / 2 + 3) { b.y += (b.y < a.y ? -1 : 1) * (over + 0.5); hit = true; }
        }
        b.y = clamp(b.y, h + 4, size[1] - h - 4);
      }
      if (!hit) return;
    }
  }
}

/** 0 to 1: how much a tag's box b lies on the line from q to r. */
function nearLine(q, r, b) {
  let n = 0;
  for (let i = 0; i <= 10; i++) {
    const x = q[0] + (r[0] - q[0]) * i / 10, y = q[1] + (r[1] - q[1]) * i / 10;
    if (x > b.x0 - 12 && x < b.x1 + 12 && y > b.y0 - 12 && y < b.y1 + 12) n++;
  }
  return n / 11;
}

function cross(ax, ay, bx, by, cx, cy, dx, dy) {
  const s = (px, py, qx, qy, rx, ry) => (qx - px) * (ry - py) - (qy - py) * (rx - px);
  return s(ax, ay, bx, by, cx, cy) * s(ax, ay, bx, by, dx, dy) < 0 && s(cx, cy, dx, dy, ax, ay) * s(cx, cy, dx, dy, bx, by) < 0;
}
