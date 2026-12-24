// Small helpers every file uses.
export const $ = (sel, root = document) => root.querySelector(sel);

/** el("button.btn.small", {title, onclick}, child, "text") */
export function el(spec, props, ...kids) {
  const [tag, ...cls] = spec.split(".");
  const e = document.createElement(tag || "div");
  if (cls.length) e.className = cls.join(" ");
  for (const [k, v] of Object.entries(props || {})) {
    if (v === undefined || v === null) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k in e && k !== "list" && k !== "form") e[k] = v;
    else e.setAttribute(k, v);
  }
  e.append(...kids.flat().filter(k => k !== null && k !== undefined));
  return e;
}

export function svg(inner, box = "0 0 24 24") {
  const t = document.createElement("template");
  t.innerHTML = `<svg viewBox="${box}" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${inner}</svg>`;
  return t.content.firstChild;
}

/** Write text only when it changed: most of the window is written 60 times a second. */
export function put(node, text) {
  if (node._t !== text) { node._t = text; node.textContent = text; }
}
export function flip(node, cls, on) {
  if (!!node["_" + cls] !== !!on) { node["_" + cls] = !!on; node.classList.toggle(cls, !!on); }
}

/** Pixels for a size of the design: the whole window grows on a tall screen, and so does what is drawn by hand. */
let unit = 1;
export const measure = () => { unit = parseFloat(getComputedStyle(document.documentElement).fontSize) / 10 || 1; };
measure();
addEventListener("resize", measure);
export const U = (px = 1) => px * unit;
/** The same for a node inside a panel: the unit of that panel, which goes with the panel's size (--u in the style sheets). */
export const unitOf = n => parseFloat(getComputedStyle(n).getPropertyValue("--u")) / 10 || unit;
/** And for what is drawn over the 3D view. */
let over = 1;
export const setViewUnit = k => { over = k; };
export const VU = (px = 1) => px * over;
export const LEAST = 11;          // px, no text is smaller
export const fontOf = (n, px, bold = false) => `${bold ? "600 " : ""}${Math.max(unitOf(n) * px, LEAST).toFixed(1)}px Bahnschrift, "DIN Alternate", "Segoe UI", sans-serif`;

export const clamp = (v, lo, hi) => Math.min(Math.max(v, lo), hi);
export const lerp = (a, b, s) => a + (b - a) * s;
export const deg = r => r * 180 / Math.PI;
export const rad = d => d * Math.PI / 180;
/** A value as it is shown: an angle in degrees, a stress in MPa, everything else as it is. unshown: back again. */
const OTHER = { rad: ["\u00b0", 180 / Math.PI], Pa: ["MPa", 1e-6] };
export const shownUnit = u => OTHER[u]?.[0] ?? u;
export const shown = (v, u) => u in OTHER && typeof v === "number" ? +(v * OTHER[u][1]).toPrecision(6) : v;
export const unshown = (v, u) => u in OTHER ? v / OTHER[u][1] : v;
export const scaled = u => u in OTHER;
export const cap = s => s.charAt(0).toUpperCase() + s.slice(1);

const groups = [0, 1, 2, 3, 4].map(d => new Intl.NumberFormat("en-GB", { minimumFractionDigits: d, maximumFractionDigits: d }));
/** Number with thousands separators, a real minus and no "-0". */
export function num(v, d = 0) {
  if (v === null || v === undefined || !Number.isFinite(v)) return "\u2013";
  let s = groups[d].format(v);
  if (s[0] === "-") s = /[1-9]/.test(s) ? "\u2212" + s.slice(1) : s.slice(1);
  return s;
}

/** A standing arm trembles a little, as a real one does: its numbers stand still all the same. A value is drawn out over a third
    of a second and shown again only when it has left the step it is shown in. A change larger than the trembling passes at once. */
export class Calm {
  constructor() { this.m = new Map(); }
  /** k: any name, now: s, band: how large the trembling is, step: of what is shown. */
  at(k, v, now, band, step) {
    let c = this.m.get(k);
    if (!Number.isFinite(v)) { this.m.delete(k); return v; }
    if (!c) this.m.set(k, c = { y: v, s: v, t: now });
    const dt = now - c.t; c.t = now;
    if (Math.abs(v - c.y) > band || dt > 1) c.y = c.s = v;
    else { c.y += (v - c.y) * (1 - Math.exp(-dt / 0.35)); if (Math.abs(c.y - c.s) > Math.max(0.7 * step, 0.25 * band)) c.s = c.y; }
    return c.s;
  }
}

export class Bus {
  constructor() { this.m = new Map(); }
  on(k, f) { (this.m.get(k) || this.m.set(k, new Set()).get(k)).add(f); return () => this.m.get(k).delete(f); }
  emit(k, ...v) { for (const f of this.m.get(k) || []) f(...v); }
}
