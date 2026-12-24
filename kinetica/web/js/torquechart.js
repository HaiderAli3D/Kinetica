// Torque against speed for one motor, inside what the motor can give. Speed counts forwards while the motor drives and
// backwards while it brakes, so one curve is the limit for both. The curve comes from the server (/api/motors).
import { el, num, fontOf, unitOf, LEAST } from "./util.js";
import { bus } from "./store.js";

const TRAIL = 1.2;               // s of the live point's way that stay on the chart
const BACK = 0.55;               // how far the braking side goes, of the driving side

export class TorqueChart {
  constructor(joint) {
    this.color = getComputedStyle(document.documentElement).getPropertyValue(`--${joint}`).trim();
    this.back = el("canvas"); this.front = el("canvas");
    this.node = el("div.torque", { role: "img", "aria-label": "Torque against speed" }, this.back, this.front);
    this.trail = []; this.past = null; this.share = 1; this.c = null;
    new ResizeObserver(() => this.size()).observe(this.node);
    bus.on("zoom", () => this.size());
    this.at = null;                                          // px, the pointer over it: what the motor can give at that speed is told
    this.node.addEventListener("pointermove", e => { this.at = e.clientX - this.node.getBoundingClientRect().left; });
    this.node.addEventListener("pointerleave", () => { this.at = null; });
  }

  /** c: {speed, torque, limit, top: rad/s, v}. share: of the limit that is in force now, 0 to 1. */
  curve(c, share = this.share) { if (c === this.c && share === this.share) return; this.c = c; this.share = share; this.ground(); }

  /** The way of a whole hit: {w, tau, lim: arrays, from, to: rows}, or null. */
  path(p) { this.past = p; this.ground(); }

  size() {
    const w = this.node.clientWidth, h = this.node.clientHeight, k = devicePixelRatio || 1;
    if (!w || !h) return;
    for (const c of [this.back, this.front]) { c.width = Math.round(w * k); c.height = Math.round(h * k); }
    this.w = w; this.h = h; this.k = k; this.u = unitOf(this.node); this.f = Math.max(11.5 * this.u, LEAST);      // f: px, the height of the words
    this.ground(); this.still = null;
  }

  /** Where speed x and torque y are, px. */
  X(x) { return this.l + (x - this.x0) / (this.x1 - this.x0) * (this.w - this.l - this.u * 4); }
  Y(y) { return this.b - y / this.y1 * (this.b - this.f - this.u * 5); }

  /** The limit at a speed. */
  top(x) {
    const { speed: S, torque: T, limit } = this.c, i = Math.min(Math.max((x - S[0]) / (S[1] - S[0]), 0), S.length - 1), a = Math.floor(i), b = Math.min(a + 1, S.length - 1);
    return Math.min(T[a] + (T[b] - T[a]) * (i - a), limit);
  }

  /** What stays: the axes, the limit and the hit. */
  ground() {
    const { c, w, h, k, u, f } = this;
    if (!c || !w) return;
    const g = this.back.getContext("2d"), S = c.speed, most = S[S.length - 1];
    g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, w, h);
    g.font = fontOf(this.node, 11.5);
    this.x0 = -most * BACK; this.x1 = most * 1.03; this.y1 = Math.max(c.limit, 1);
    this.l = u * 6 + g.measureText(num(this.y1)).width; this.b = h - f - u * 7;
    const X = x => this.X(x), Y = y => this.Y(y), cut = c.limit * this.share;
    const line = (f, close) => { g.beginPath(); for (let x = this.x0; x <= this.x1 + 1e-6; x += (this.x1 - this.x0) / 240) g.lineTo(X(x), Y(f(x))); if (close) { g.lineTo(X(this.x1), Y(0)); g.lineTo(X(this.x0), Y(0)); g.closePath(); } };
    // what the motor can give
    line(x => Math.min(this.top(x), cut), true); g.fillStyle = "rgba(174,183,193,.10)"; g.fill();
    // scales
    g.fillStyle = "#8a949f"; g.textBaseline = "middle"; g.textAlign = "right";
    for (const y of [0, 0.5, 1].map(s => s * this.y1)) { g.fillText(num(y), this.l - u * 5, Y(y)); g.globalAlpha = 0.18; g.fillRect(this.l, Math.round(Y(y)), w - this.l, 1); g.globalAlpha = 1; }
    g.textBaseline = "alphabetic"; g.textAlign = "center";
    const step = most > 100 ? 50 : most > 60 ? 25 : w < 21 * f ? 20 : 10;
    for (let x = Math.ceil(this.x0 / step) * step; x <= this.x1; x += step) if (X(x) < w - f * 5.6) g.fillText(num(x), X(x), h - u * 4);
    const last = `${num(c.top)} rad/s`; g.textAlign = "right"; g.fillText(last, w - u * 2, h - u * 4);
    g.globalAlpha = 0.35; g.fillRect(Math.round(X(0)), Y(this.y1), 1, this.b - Y(this.y1)); g.globalAlpha = 1;
    g.fillStyle = "#7f8994"; g.textAlign = "left"; g.fillText("N\u00b7m", 0, f - 1); g.textAlign = "right"; g.fillText("Braking", X(0) - u * 6, f - 1); g.textAlign = "left"; g.fillText("Driving", X(0) + u * 6, f - 1);
    // the limit, and the lower one that the torque limit makes
    line(x => this.top(x)); g.lineWidth = this.share < 0.995 ? 1.2 : 1.6; g.strokeStyle = this.share < 0.995 ? "#7f8994" : "#dfe5ea";
    if (this.share < 0.995) g.setLineDash([4, 4]);
    g.stroke(); g.setLineDash([]);
    if (this.share < 0.995) { line(x => Math.min(this.top(x), cut)); g.lineWidth = 1.6; g.strokeStyle = "#dfe5ea"; g.stroke(); }
    if (this.past) this.way(g, this.past);
  }

  /** Under the pointer: that speed, and the most torque at it. */
  tell(g) {
    const { u, f, w } = this, s = this.x0 + (this.at - this.l) / (w - this.l - u * 4) * (this.x1 - this.x0), most = Math.min(this.top(s), this.c.limit * this.share), x = this.at, y = this.Y(most);
    const words = [`${num(Math.abs(s), 1)} rad/s`, `up to ${num(most, 1)} N\u00b7m`];
    g.font = fontOf(this.node, 11.5);
    const W = Math.max(...words.map(t => g.measureText(t).width)) + u * 14, H = f * 2.6 + u * 8, left = x + u * 10 + W > w ? x - u * 10 - W : x + u * 10, top = Math.min(Math.max(y + u * 10, f + u * 6), this.b - H - u * 2);
    g.globalAlpha = 0.6; g.fillStyle = "#eef2f5"; g.fillRect(x, y, 1, this.b - y); g.globalAlpha = 1;
    g.beginPath(); g.arc(x, y, 3.5 * u, 0, 7); g.fill();
    g.fillStyle = "rgba(12,15,18,.94)"; g.beginPath(); g.roundRect(left, top, W, H, 5 * u); g.fill();
    g.textAlign = "left"; g.fillStyle = "#eef2f5"; words.forEach((t, i) => g.fillText(t, left + u * 7, top + u * 3 + f * 1.25 * (i + 1) - f * 0.2));
  }

  way(g, { w, tau, from, to }) {
    g.save(); g.beginPath(); g.rect(this.l, 0, this.w - this.l, this.b + 1); g.clip();
    g.beginPath();
    let was = 0;
    for (let i = from; i < to; i++) { const s = Math.sign(tau[i]) || was || 1; g[s === was ? "lineTo" : "moveTo"](this.X(w[i] * s), this.Y(Math.abs(tau[i]))); was = s; }
    g.strokeStyle = this.color; g.globalAlpha = 0.85; g.lineWidth = 2.4; g.lineJoin = "round"; g.stroke();
    g.restore();
  }

  /** What moves: the point where the motor works now, and where it has just been. t: s, w: rad/s, tau: N.m, lim: N.m available. trail: false in a replay. */
  step(t, w, tau, lim, trail = true) {
    if (!this.c || !this.w || !Number.isFinite(tau)) return;
    const T = this.trail;
    if (!trail || T.length && T[T.length - 1].t > t) T.length = 0;
    if (trail && (!T.length || T[T.length - 1].t < t)) T.push({ t, w, tau });
    while (T.length && T[0].t < t - TRAIL) T.shift();
    // at rest nothing is drawn again
    const key = `${T.length && (T[0].w !== w || T[0].tau !== tau) ? t : ""}|${w.toFixed(2)}|${tau.toFixed(2)}|${lim.toFixed(1)}|${this.x1}|${this.h}|${this.at}`;
    if (key === this.still) return;
    this.still = key;
    const g = this.front.getContext("2d"), k = this.k, u = this.u, s = Math.sign(tau) || 1, x = this.X(Math.min(Math.max(w * s, this.x0), this.x1)), y = this.Y(Math.abs(tau)), top = this.Y(Math.min(lim, this.y1));
    g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, this.w, this.h);
    g.lineCap = "round"; g.strokeStyle = this.color; g.lineWidth = 2.6;
    for (let i = 1; i < T.length; i++) {
      const a = T[i - 1], b = T[i], sa = Math.sign(a.tau) || 1, sb = Math.sign(b.tau) || 1;
      if (sa !== sb) continue;
      g.globalAlpha = Math.max(0, 1 - (t - b.t) / TRAIL) * 0.9;
      g.beginPath(); g.moveTo(this.X(Math.max(a.w * sa, this.x0)), this.Y(Math.abs(a.tau))); g.lineTo(this.X(Math.max(b.w * sb, this.x0)), this.Y(Math.abs(b.tau))); g.stroke();
    }
    // how much is left above it
    g.globalAlpha = 0.5; g.strokeStyle = "#eef2f5"; g.lineWidth = 1.2; g.beginPath(); g.moveTo(x, y); g.lineTo(x, top); g.moveTo(x - 4 * u, top); g.lineTo(x + 4 * u, top); g.stroke();
    g.globalAlpha = 1; g.beginPath(); g.arc(x, y, 5 * u, 0, 7); g.fillStyle = this.color; g.fill(); g.lineWidth = 2; g.strokeStyle = "#eef2f5"; g.stroke();
    if (this.at !== null && this.at > this.l) this.tell(g);
  }
}
