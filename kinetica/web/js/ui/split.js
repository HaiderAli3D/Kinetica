// Every border that can be dragged, all made of the same grip: between panes (Split), under rows of charts (Rows),
// between the columns of a table (Columns), and at the corner of a card that floats (Float).
// Sizes are remembered as shares of the space they divide, so they hold in a window of another size; what does not
// fit there is evened out by solve() and never pushed out of the picture.
import { el, clamp, U, unitOf } from "../util.js";
import { S, bus, keep } from "../store.js";
import { solve, push, sum } from "./share.js";

const STEP = 16;                 // px, one press of an arrow key. With Shift four times that
const HINT = "Drag to resize, double-click to reset";
const REM = () => U(10);         // px

// ------------------------------------------------------------------ what is remembered
export const recall = key => S.ui.sizes?.[key];
/** Shares by key. null forgets one. */
export function remember(values) {
  const s = { ...S.ui.sizes };
  for (const [k, v] of Object.entries(values)) if (v === null) delete s[k]; else s[k] = Math.round(v * 1e4) / 1e4;
  keep({ sizes: Object.keys(s).length ? s : null });
}
/** Every size as it comes. */
export function resetSizes() { keep({ sizes: null, menus: null }); bus.emit("sizes"); }

// ------------------------------------------------------------------ dragging
const root = document.documentElement;
/** Follow a drag on a node, once a picture. The pointer is held, so a fast hand does not lose it. */
export function drag(node, { start, move, end, cursor = "" }) {
  let d = null, frame = 0;
  const run = () => { frame = 0; if (d) move(d.dx, d.dy); };
  const stop = () => {
    if (!d) return;
    if (frame) { cancelAnimationFrame(frame); run(); }
    const moved = d.on;
    d = null;
    node.classList.remove("on"); root.classList.remove("sizing"); root.style.removeProperty("--sizing");
    end?.(moved);
    if (moved) bus.emit("sized");                            // what waits for the end of a drag, such as the text of the charts
  };
  node.addEventListener("pointerdown", e => {
    if (e.button !== 0 || d || e.target.closest("button, input, select") && e.target.closest("button, input, select") !== node) return;
    e.stopPropagation();
    try { node.setPointerCapture(e.pointerId); } catch { /* the pointer has gone already */ }
    d = { id: e.pointerId, x: e.clientX, y: e.clientY, dx: 0, dy: 0, on: false };
    node.classList.add("on"); root.classList.add("sizing"); root.style.setProperty("--sizing", cursor || getComputedStyle(node).cursor);
    start?.();
  });
  node.addEventListener("pointermove", e => {
    if (!d || e.pointerId !== d.id) return;
    d.dx = e.clientX - d.x; d.dy = e.clientY - d.y;
    if (!d.on && Math.hypot(d.dx, d.dy) < 2) return;
    d.on = true;
    frame ||= requestAnimationFrame(run);
  });
  for (const k of ["pointerup", "pointercancel", "lostpointercapture"]) node.addEventListener(k, e => { if (d && e.pointerId === d.id) stop(); });
}

/** The grip on a border: a short bar that is always to be seen. axis: the way it moves, x, y or xy (a corner). */
export function grip({ axis, label, start, move, end, reset, cls = "" }) {
  const n = el(`div.grip.grip-${axis}${cls}`, { tabIndex: 0, role: "separator", "aria-orientation": axis === "x" ? "vertical" : "horizontal", "aria-label": label, title: HINT }, el("i"));
  drag(n, { start, move, end });
  n.addEventListener("dblclick", e => { e.stopPropagation(); reset(); bus.emit("sized"); });
  n.addEventListener("click", e => e.stopPropagation());
  n.addEventListener("keydown", e => {
    const by = STEP * (e.shiftKey ? 4 : 1), k = { ArrowLeft: [-by, 0], ArrowRight: [by, 0], ArrowUp: [0, -by], ArrowDown: [0, by] }[e.key];
    if (!k || axis === "x" && !k[0] || axis === "y" && !k[1]) return;
    e.preventDefault(); e.stopPropagation();
    start?.(); move(...k); end?.(true); bus.emit("sized");
  });
  return n;
}

// ------------------------------------------------------------------ panes
/** Panes side by side (axis x) or one over the other (y), with a grip between each two.
    panes: [{id, node, size(whole, rem): px by default or null for the one that takes the rest, min: rem, w0, h0: rem, the size at
    which its text has its normal height, lo, hi: how far the text goes below and above that}]. */
export class Split {
  constructor(key, axis, panes) {
    this.key = key; this.axis = axis; this.x = [];
    this.panes = panes.map(p => ({ on: true, ...p }));
    for (const p of this.panes) {
      p.box = el("div.pane", {}, p.node);
      p.box.dataset.pane = `${key}.${p.id}`;
      for (const k of ["w0", "h0", "lo", "hi"]) if (p[k]) p.box.style.setProperty("--" + k, p[k]);
      p.grip = grip({ axis, label: `${p.label || p.id} size`, start: () => { this.from = [...this.x]; }, end: moved => { if (moved) this._store(); },
        move: (dx, dy) => { const L = this.live(), i = L.indexOf(p) - 1; this._set(push(this.from, L.map(q => this._min(q)), i, axis === "x" ? dx : dy)); },
        // this border as it comes, and what it had squeezed further along
        reset: () => { const L = this.live(), i = L.indexOf(p); this.forget(L.filter((q, k) => k === i || k === i - 1 || this.x[k] <= this._min(q) + 1)); } });
    }
    this.node = el(`div.split.split-${axis}`);
    this._fill();
    new ResizeObserver(() => this.layout()).observe(this.node);
    bus.on("sizes", () => this.layout());
  }

  live() { return this.panes.filter(p => p.on); }
  _id(p) { return `${this.key}.${typeof p.memory === "function" ? p.memory() : p.id}`; }
  _min(p) { return (typeof p.min === "function" ? p.min() : p.min) * REM(); }
  /** Only what comes or goes is touched: a pane that stays keeps its scroll, its animations and the 3D view as they are. */
  _fill() {
    const want = this.live().flatMap((p, i) => i ? [p.grip, p.box] : [p.box]);
    for (const n of [...this.node.children]) if (!want.includes(n)) n.remove();
    want.forEach((n, i) => { if (this.node.children[i] !== n) this.node.insertBefore(n, this.node.children[i] || null); });
  }

  /** Show or hide a pane. */
  show(id, on) {
    const p = this.panes.find(q => q.id === id);
    if (p.on === on) return;
    p.on = on;
    this._fill(); this.layout();
  }

  forget(panes) { remember(Object.fromEntries(panes.map(p => [this._id(p), null]))); this.layout(); }

  layout() {
    const whole = this.axis === "x" ? this.node.clientWidth : this.node.clientHeight;
    if (!whole || root.classList.contains("sizing") && this.from) return;
    const L = this.live(), W = this.W = whole - (L.length - 1) * this._gap(), r = REM();
    const flex = Math.max(L.findIndex(p => p.size(W, r) === null), 0);
    this._set(solve(W, L.map((p, i) => i === flex ? 0 : recall(this._id(p)) !== undefined ? recall(this._id(p)) * W : p.size(W, r)), L.map(p => this._min(p)), flex));
  }

  _gap() { return Math.max(10, U(11)); }
  _set(x) {
    this.x = x;
    this.node.style[this.axis === "x" ? "gridTemplateColumns" : "gridTemplateRows"] = x.map(v => `${v.toFixed(1)}px`).join(` ${this._gap()}px `);
  }
  _store() {
    this.from = null;
    const L = this.live(), r = REM();
    remember(Object.fromEntries(L.map((p, i) => [p, this.x[i] / this.W]).filter(([p]) => p.size(this.W, r) !== null).map(([p, v]) => [this._id(p), v])));
  }
}

// ------------------------------------------------------------------ rows of charts
/** The height of the rows in a grid of charts, which then scrolls. least: of the local unit. */
export class Rows {
  constructor(key, grid, least = 9) {
    this.key = key; this.grid = grid; this.least = least;
    grid.classList.add("charts");
    new ResizeObserver(() => this.layout()).observe(grid);
    bus.on("sizes", () => this.layout());
  }
  /** Give a chart its grip. */
  add(node) {
    let from, row;
    node.append(grip({ axis: "y", label: "Chart height", cls: ".row-grip",
      start: () => {                                         // a chart may be several rows high, and its border moves by what all rows down to it gain
        const span = +(/span (\d+)/.exec(getComputedStyle(node).gridRow)?.[1] || 1);
        from = node.offsetHeight / span; row = Math.round((node.offsetTop - this.grid.firstChild.offsetTop) / from) + span;
      },
      move: (dx, dy) => this._set(from + dy / row), end: moved => { if (moved) remember({ [this.key]: this.h / this.grid.clientHeight }); this.busy = false; },
      reset: () => { remember({ [this.key]: null }); this.layout(); } }));
    return node;
  }
  layout() {
    if (!this.grid.clientHeight || root.classList.contains("sizing") && this.busy) return;
    const s = recall(this.key);
    if (s === undefined) { this.grid.classList.remove("sized"); return; }
    this._set(s * this.grid.clientHeight); this.busy = false;
  }
  _set(h) {
    this.busy = true;
    this.h = clamp(h, this.least * 10 * unitOf(this.grid), Math.max(this.grid.clientHeight * 1.5, 160));
    this.grid.style.setProperty("--row", this.h.toFixed(1) + "px");
    this.grid.classList.add("sized");
  }
}

// ------------------------------------------------------------------ columns of a table
/** The widths of a table's columns, by the borders of its head. cols: [{id, w: rem, min: rem or a function that gives px, gone: rem}], w null: takes the rest.
    gone: in a table narrower than that the column is not there (the table has the class tight).
    whole: no column is made narrower than its min: a table with no room for that is wider than its place, which then scrolls sideways.
    onOver(): that has begun or ended. */
export class Columns {
  constructor(key, cols, { whole = false, onOver } = {}) {
    this.key = key; this.cols = cols; this.whole = whole; this.onOver = onOver;
    this.flex = Math.max(cols.findIndex(c => c.w === null), 0);
    this.ro = new ResizeObserver(() => this.layout());
    bus.on("sizes", () => this.layout());
  }
  /** The table, each time it is made new. */
  attach(table) {
    this.ro.disconnect();
    this.t = table; this.col = this.cols.map(() => el("col"));
    table.classList.add("fixed");
    table.prepend(el("colgroup", {}, ...this.col));
    [...table.tHead.rows[0].cells].forEach((th, i) => {
      if (i) th.prepend(grip({ axis: "x", label: "Column width", cls: ".col-grip", start: () => { this.from = [...this.x]; }, end: moved => { this.from = null; if (moved) this._store(); },
        move: dx => this._set(push(this.from, this._min(), i - 1, dx)), reset: () => { const min = this._min(); remember(Object.fromEntries(this.x.map((v, k) => k).filter(k => k === i || k === i - 1 || this.x[k] <= min[k] + 1).map(k => [this._id(k), null]))); this.layout(); } }));
    });
    this.ro.observe(table.parentNode || table);
    return table;
  }
  _id(i) { return `${this.key}.${this.cols[i].id}`; }
  _min() { const k = 10 * unitOf(this.t); return this.cols.map(c => this.tight && c.gone ? 0 : typeof c.min === "function" ? c.min() : c.min * k); }
  layout() {
    let W = this.t?.parentNode ? this.t.parentNode.clientWidth - this._pad() : 0;
    if (W <= 0 || this.from) return;
    if (this.whole) { const need = Math.ceil(sum(this._min())), over = need > W; if (this.t.classList.contains("over") !== over) { this.t.classList.toggle("over", over); if (this.onOver) queueMicrotask(this.onOver); } this.t.style.width = over ? need + "px" : ""; W = Math.max(W, need); }
    this.W = W;
    const k = 10 * unitOf(this.t), all = sum(this.cols.map(c => c.w || 0)) * k, more = this.cols[this.flex].w === null ? 1 : Math.max(W / all, 0.2);
    this.tight = this.cols.some(c => W < (c.gone || 0) * k); this.t.classList.toggle("tight", this.tight);
    this._set(solve(W, this.cols.map((c, i) => this.tight && c.gone ? 0 : recall(this._id(i)) !== undefined ? recall(this._id(i)) * W : c.w === null ? 0 : c.w * k * more), this._min(), this.tight && this.cols[this.flex].gone ? 0 : this.flex));
  }
  _pad() { const c = getComputedStyle(this.t.parentNode); return parseFloat(c.paddingLeft) + parseFloat(c.paddingRight); }
  _set(x) { this.x = x; x.forEach((v, i) => { this.col[i].style.width = v.toFixed(1) + "px"; }); }
  _store() { remember(Object.fromEntries(this.cols.map((c, i) => [this._id(i), this.x[i] / this.W]).filter((_, i) => i !== this.flex && !(this.tight && (this.cols[i].gone || !i))))); }
}

// ------------------------------------------------------------------ cards that float over the view
/** A card over the view: moved by its title, made larger with everything on it by its corner. home(card, view): {x, y} px, where it
    stands before anyone moves it. placed(rect): told where it is. */
export class Float {
  constructor(key, card, head, view, { home, placed = () => {} }) {
    Object.assign(this, { key, card, view, home, placed });
    card.classList.add("floating"); head.classList.add("mover");
    head.title = "Drag to move";
    let from;
    drag(head, { cursor: "grabbing", start: () => { from = { ...this.at }; }, move: (dx, dy) => this._put(from.x + dx, from.y + dy),
      end: moved => { if (moved) { this._keepPlace(); this._tell(); } } });
    head.addEventListener("dblclick", e => { if (e.target.closest("button")) return; remember({ [key + ".x"]: null, [key + ".y"]: null }); this.layout(); });
    card.append(this.corner = grip({ axis: "xy", label: "Card size", start: () => { from = { k: this.k, w: card.offsetWidth, h: card.offsetHeight }; },
      move: (dx, dy) => { this._scale(from.k * Math.max((from.w + dx) / from.w, (from.h + dy) / from.h)); this._put(this.at.x, this.at.y); },
      end: moved => { if (!moved) return; remember({ [key + ".k"]: this.k / 4 }); if (recall(key + ".x") !== undefined) this._keepPlace(); this.layout(); }, reset: () => { remember({ [key + ".k"]: null }); this.layout(); } }));
    this.ro = new ResizeObserver(() => this.layout());
    this.off = bus.on("sizes", () => this.layout());
  }
  /** It is on the screen now, or no more. */
  show(on) { if (on) { this.ro.observe(this.view); this.layout(); } else { this.ro.disconnect(); this.placed(null); } }
  drop() { this.show(false); this.off(); }
  /** Where it stands, as shares of the room it has to move in: another size of card or view has other room. */
  _keepPlace() { const f = this._free(); remember({ [this.key + ".x"]: f.w > 0 ? this.at.x / f.w : 0, [this.key + ".y"]: f.h > 0 ? this.at.y / f.h : 0 }); }
  _free() { return { w: this.view.clientWidth - this.card.offsetWidth, h: this.view.clientHeight - this.card.offsetHeight }; }
  _scale(k) {
    // no larger than fits from its own corner to the far edges, no smaller than can be read
    const c = this.card, least = 0.86, u = this.k || 1, w = c.offsetWidth / u, h = c.scrollHeight / u, W = this.view.clientWidth - 16, H = this.view.clientHeight - 16;
    this.k = clamp(k, least, Math.max(least, Math.min(2.4, W / w, H / h)));
    c.style.setProperty("--k", this.k.toFixed(3));
  }
  _put(x, y) {
    const f = this._free();
    this.at = { x: clamp(x, 0, Math.max(f.w, 0)), y: clamp(y, 0, Math.max(f.h, 0)) };
    Object.assign(this.card.style, { left: this.at.x.toFixed(1) + "px", top: this.at.y.toFixed(1) + "px", right: "auto" });
  }
  layout() {
    if (!this.card.isConnected || this.card.hidden || !this.view.clientWidth) return;
    this._scale((recall(this.key + ".k") ?? 0.25) * 4);
    const x = recall(this.key + ".x"), y = recall(this.key + ".y"), f = this._free(), h = this.home(this.card, this.view);
    this._put(x === undefined ? h.x : x * f.w, y === undefined ? h.y : y * f.h);
    this._tell();
  }
  _tell() { this.placed({ x: this.at.x, w: this.card.offsetWidth, W: this.view.clientWidth }); }
}
