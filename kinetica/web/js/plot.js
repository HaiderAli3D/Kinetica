// One plot of a few lines against time, on uPlot, with marks, level lines and a replay cursor.
import uPlot from "uplot";
import { el, num, put, flip, unitOf, fontOf, LEAST } from "./util.js";
import { bus } from "./store.js";

const css = v => v.startsWith("var(") ? getComputedStyle(document.documentElement).getPropertyValue(v.slice(4, -1)).trim() : v;

// Charts are drawn again to fill their place, a few in each picture, so that dragging a border stays smooth however many there are
const waiting = new Set(), all = new Set(), BUDGET = 5;      // ms of a picture
let next = 0;
function soon(p) { waiting.add(p); next ||= requestAnimationFrame(work); }
function work() {
  next = 0;
  const t = performance.now();
  for (const p of waiting) { waiting.delete(p); p.fit(); if (performance.now() - t > BUDGET) break; }
  if (waiting.size) next = requestAnimationFrame(work);
}
bus.on("sized", () => { for (const p of all) soon(p); });

export function digits(v) { const a = Math.abs(v); return a >= 100 ? 0 : a >= 10 ? 1 : 2; }

export class Plot {
  /** lines: [{name, color, dash, full}]. opt: {title, unit, xUnit, xText(v), sync, onZoom(min, max), onPoint(x): the pointer moves on it, onLeave(), onPick(x): a click, range(min, max), span: the least the axis covers, zero: it starts at 0, close(), low: the lowest value in sight is told and marked, extra: a node for its head} */
  constructor(lines, opt) {
    this.lines = lines; this.opt = opt;
    this.marks = []; this.peak = false; this.levels = opt.levels || []; this.cursor = null;
    this.vals = lines.map(l => {
      const v = el("b"), i = el("i");
      i.style.background = l.dash ? `repeating-linear-gradient(90deg, ${l.color} 0 4px, transparent 4px 7px)` : l.color;
      return { v, node: el("span.key", { title: l.full }, lines.length > 1 || l.name ? i : null, l.name || "", v) };
    });
    this.least = opt.low ? el("b") : null;
    this.head = el("header", {}, el("span.name", {}, opt.title, opt.unit ? el("span.unit", {}, " " + opt.unit) : null), el("span.legend", {}, ...this.vals.map(v => v.node), this.least && el("span.key.low", {}, "Lowest", this.least)), opt.extra,
      opt.close ? el("button.x", { type: "button", title: "Remove", "aria-label": `Remove ${opt.title}`, onclick: opt.close }, "\u00d7") : null);
    this.body = el("div.canvas");
    this.node = el("figure.plot", {}, this.head, this.body);
    if (opt.onZoom) this.body.addEventListener("dblclick", () => opt.onZoom(null, null));
    if (opt.onPoint) this.body.addEventListener("pointermove", e => { const r = this.u.over.getBoundingClientRect(), x = e.clientX - r.left; if (x >= 0 && x <= r.width) opt.onPoint(this.u.posToVal(x, "x")); });
    if (opt.onLeave) this.body.addEventListener("pointerleave", () => opt.onLeave());
    if (opt.onPick) {
      let from = null;
      this.body.addEventListener("pointerdown", e => { from = e.button === 0 ? e : null; });
      this.body.addEventListener("pointerup", e => { const r = this.u.over.getBoundingClientRect(), x = e.clientX - r.left; if (from && Math.hypot(e.clientX - from.clientX, e.clientY - from.clientY) < 4 && x >= 0 && x <= r.width) opt.onPick(this.u.posToVal(x, "x")); from = null; });
    }
    this.build(200, 100);
    all.add(this);
    this.ro = new ResizeObserver(() => soon(this));
    this.ro.observe(this.body);
  }

  /** Its words have the size that belongs to the panel it is on. */
  build(width, height) {
    const { opt, lines } = this, was = this.u, k = this.k = this.body.isConnected ? unitOf(this.body) : 1, U = px => px * k;
    const axis = { stroke: "#8a949f", font: fontOf(this.body, 12), grid: { stroke: "rgba(255,255,255,.055)", width: 1 }, ticks: { show: false } };
    this.u = new uPlot({
      width, height, legend: { show: false }, pxAlign: 0,
      cursor: { sync: opt.sync ? { key: opt.sync, setSeries: false } : undefined, points: { size: 6 }, drag: { x: !!opt.onZoom, y: false, setScale: false }, y: false },
      select: { show: !!opt.onZoom },
      scales: { x: { time: false }, y: { range: opt.range || ((u, a, b) => {
        if (a === null) return [0, opt.span || 1];
        // a steady value is a level line, not a plunge from corner to corner: the axis always covers a span that means something
        if (opt.zero) a = Math.min(a, 0);
        const least = opt.span || Math.max(Math.abs(a), Math.abs(b)) * 0.02 || 1, p = (b - a) * 0.07;
        if (b - a < least) { if (opt.zero || a >= 0 && a < least) b = Math.max(b, a + least); else { const m = (a + b) / 2; a = m - least / 2; b = m + least / 2; } }
        return [a >= 0 && a - p < 0 || opt.zero && a === 0 ? Math.min(a, 0) : a - p, b + p];
      }) } },
      series: [{}, ...lines.map(l => ({ stroke: css(l.color), width: 1.7, dash: l.dash ? [5, 4] : undefined, points: { show: false }, spanGaps: false }))],
      axes: [{ ...axis, size: U(20), gap: 3, space: U(44), values: (u, v) => { const s = v.map(opt.xText || (x => num(x))); if (opt.xUnit) for (let i = s.length - 1; i >= 0; i--) if (s[i]) { s[i] += ` ${opt.xUnit}`; break; } return s; } },
        { ...axis, size: U(46), gap: 4, space: U(24), values: (u, v) => { const d = v.length > 1 ? Math.max(0, Math.min(4, -Math.floor(Math.log10(Math.abs(v[1] - v[0])) + 1e-9))) : 0; let was = null; return v.map(x => { const t = num(x, d); if (t === was) return ""; was = t; return t; }); } }],
      hooks: { draw: [u => this._over(u)], setCursor: [u => this._read(u.cursor.idx)], setSelect: [u => {
        if (u.select.width > 6) opt.onZoom(u.posToVal(u.select.left, "x"), u.posToVal(u.select.left + u.select.width, "x"));
        u.setSelect({ left: 0, width: 0, top: 0, height: 0 }, false);
      }] },
    }, was ? was.data : [[0], ...lines.map(() => [0])], this.body);
    if (was) { was.destroy(); if (this.view) this.u.setScale("x", { min: this.view[0], max: this.view[1] }); this._read(null); }
  }

  fit() {
    const w = this.body.clientWidth, h = this.body.clientHeight;
    if (!(w > 20 && h > 20)) return;
    if (Math.abs(unitOf(this.body) / this.k - 1) > 0.04 && !document.documentElement.classList.contains("sizing")) return this.build(w, h);       // not in the middle of a drag
    if (w !== this.u.width || h !== this.u.height) this.u.setSize({ width: w, height: h });
  }

  set(x, ys, view) {
    this.view = view;
    this.u.batch(() => {
      this.u.setData([x, ...ys], !view);
      if (view) this.u.setScale("x", { min: view[0], max: view[1] });
    });
    if (this.least) {
      const y = ys[0];
      let k = -1;
      for (let i = 0; i < x.length; i++) if ((!view || x[i] >= view[0] && x[i] <= view[1]) && y[i] !== null && (k < 0 || y[i] < y[k])) k = i;
      this.lowAt = k < 0 ? null : [x[k], y[k]]; put(this.least, k < 0 ? "\u2013" : num(y[k], digits(y[k])));
    }
    if (this.u.cursor.idx === null || this.u.cursor.left < 0) this._read(null);
  }

  _read(i) {
    const over = i !== null && i !== undefined && this.u.cursor.left >= 0;
    this.lines.forEach((l, k) => {
      if (this.opt.few && !over) { put(this.vals[k].v, ""); return; }        // many lines: a number only where the pointer is
      const d = this.u.data[k + 1];
      let v = over ? d[i] : this.still ? this.still(k, d) : d[d.length - 1];
      if (k && !this.opt.few) flip(this.vals[k].node, "none", v === undefined || v === null);      // a limit that is not there needs no name
      put(this.vals[k].v, v === undefined || v === null ? "" : (!over && this.peak && !k ? "Peak " : "") + num(v, this.opt.few ? 0 : digits(v)));
    });
  }

  _over(u) {
    const g = u.ctx, { left, top, width, height } = u.bbox, r = devicePixelRatio || 1;
    g.save();
    g.beginPath(); g.rect(left, top, width, height); g.clip();
    g.font = `${Math.max(11.5 * this.k, LEAST) * r}px Bahnschrift, 'Segoe UI', sans-serif`;
    for (const l of this.levels) {
      const y = u.valToPos(l.y, "y", true);
      if (y < top || y > top + height) continue;
      g.strokeStyle = css(l.color || "#7f8994"); g.lineWidth = r; g.setLineDash([3 * r, 3 * r]);
      g.beginPath(); g.moveTo(left, y); g.lineTo(left + width, y); g.stroke(); g.setLineDash([]);
      g.fillStyle = css(l.color || "#7f8994"); g.textAlign = "right"; g.fillText(l.text, left + width - 3 * r, y - 3 * r);
    }
    for (const m of this.marks) {
      const x = u.valToPos(m.x, "x", true);
      g.fillStyle = "rgba(255,250,240,.45)"; g.fillRect(x, top, r, height);
    }
    if (this.lowAt) { g.fillStyle = "#eef2f5"; g.beginPath(); g.arc(u.valToPos(this.lowAt[0], "x", true), u.valToPos(this.lowAt[1], "y", true), 2.6 * r, 0, 7); g.fill(); }
    if (this.cursor !== null) {
      const x = u.valToPos(this.cursor, "x", true);
      g.fillStyle = css("var(--act)"); g.fillRect(x - r, top, 2 * r, height);
    }
    g.restore();
  }

  /** The replay stands at x. read: the numbers at the head are those of that moment. */
  at(x, read = false) { if (this.cursor !== x) { this.cursor = x; this.u.redraw(false); if (read && !(this.u.cursor.left >= 0)) this._read(null); } }

  destroy() { this.ro.disconnect(); all.delete(this); waiting.delete(this); this.u.destroy(); this.node.remove(); }
}
