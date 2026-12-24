// Turns frames that arrive about 60 times a second into motion at the screen's own rate:
// a short buffer, and a clock that runs smoothly a little behind the newest frame.
import { JOINTS } from "../store.js";

const KEEP = 40;

function mixPoses(a, b, s, out) {
  for (let i = 0; i < a.length; i += 7) {
    for (let k = 0; k < 3; k++) out[i + k] = a[i + k] + (b[i + k] - a[i + k]) * s;
    let dot = 0;
    for (let k = 3; k < 7; k++) dot += a[i + k] * b[i + k];
    const sg = dot < 0 ? -1 : 1;
    let len = 0;
    for (let k = 3; k < 7; k++) { out[i + k] = a[i + k] + (sg * b[i + k] - a[i + k]) * s; len += out[i + k] ** 2; }
    len = Math.sqrt(len) || 1;
    for (let k = 3; k < 7; k++) out[i + k] /= len;
  }
  return out;
}
const mix3 = (a, b, s) => a.map((v, i) => v + (b[i] - v) * s);

export class Live {
  constructor() { this.clear(); }

  clear() { this.f = []; this.off = []; this.base = null; this.delay = 0.024; this.rate = 1; }

  setRate(r) { if (r !== this.rate) { this.rate = r; this.off = []; this.base = null; } }

  push(f, now) {
    const last = this.f[this.f.length - 1];
    if (last && (f.t < last.t || f.bodies.length !== last.bodies.length)) { const r = this.rate; this.clear(); this.rate = r; }
    this.f.push(f);
    if (this.f.length > KEEP) this.f.shift();
    // wall clock less simulated time: the least of the last half second is a frame that was not held up
    this.off.push(now - f.t / this.rate);
    if (this.off.length > 30) this.off.shift();
    const low = Math.min(...this.off), late = [...this.off].sort((a, b) => a - b)[Math.floor(this.off.length * 0.9)] - low;
    this.base = this.base === null || Math.abs(low - this.base) > 0.12 ? low : this.base + (low - this.base) * 0.06;
    this.delay += (Math.min(0.018 + late, 0.09) - this.delay) * 0.05;
  }

  /** The arm as it is to be drawn at wall time now (s). */
  at(now) {
    const F = this.f;
    if (!F.length) return null;
    const t = (now - this.base - this.delay) * this.rate;
    let i = F.length - 1;
    while (i > 0 && F[i].t > t) i--;
    const a = F[i], b = F[Math.min(i + 1, F.length - 1)];
    const s = b.t > a.t ? Math.min(Math.max((t - a.t) / (b.t - a.t), 0), 1) : 1;
    this.buf = this.buf?.length === a.bodies.length ? this.buf : new Float32Array(a.bodies.length);
    return {
      live: true, t: a.t, bodies: mixPoses(a.bodies, b.bodies, s, this.buf), fist: mix3(a.fist, b.fist, s), elbow: mix3(a.elbow, b.elbow, s),
      winding: a.winding, limiter: a.limiter, contact: a.contact, force: a.force, depth: a.depth + (b.depth - a.depth) * s, speed: a.speed,
      limited: a.limited_joint, state: a.state, pad_pos: b.pad_pos, pad_normal: b.pad_normal, pad_half: b.pad_half, pad_kind: b.pad_kind,
    };
  }
}

/** Which limiter a channel code means, as an index of the frame's limiters. */
export function limiterOf(code) { return { 0: 0, 1: 1, 7: 2, 8: 3, 9: 4, 10: 5, 3: 2, 2: 3, 5: 3, 6: 3, 4: 4 }[Math.round(code)] ?? 0; }

export class Replay {
  constructor(hit, data, forearm) {
    this.hit = hit; this.d = data; this.nb = data.bodies.length;
    this.start = Math.max(data.t[0], -(hit.time_to_land ?? 0.25) - 0.05);
    this.end = Math.min(data.t[data.t.length - 1], Math.max((hit.contact_time || 0) + 0.2, 0.25));
    this.t = this.start; this.rate = 0.1; this.playing = true;
    this.forearm = forearm;
    this.buf = new Float32Array(this.nb * 7);
  }

  row(t) {
    const T = this.d.t;
    let lo = 0, hi = T.length - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; T[m] <= t ? lo = m : hi = m; }
    return lo;
  }

  /** Stand still at this time (s from contact). */
  go(t) { this.playing = false; this.t = Math.min(Math.max(t, this.start), this.end); }

  step(dt) {
    if (!this.playing) return;
    this.t += dt * this.rate;
    if (this.t >= this.end) { this.t = this.end; this.playing = false; }
  }

  value(name) { const a = this.d.ch[name]; return a ? a[this.i] : NaN; }

  at() {
    const { d } = this, i = this.i = this.row(this.t), j = Math.min(i + 1, d.t.length - 1);
    const s = d.t[j] > d.t[i] ? Math.min(Math.max((this.t - d.t[i]) / (d.t[j] - d.t[i]), 0), 1) : 0, w = this.nb * 7;
    const c = (n, k = i) => d.ch[n][k], xyz = k => [c("fist.x", k), c("fist.y", k), c("fist.z", k)];
    mixPoses(d.poses.subarray(i * w, i * w + w), d.poses.subarray(j * w, j * w + w), s, this.buf);
    const o = this.forearm * 7;
    // the joint to name: of those something limits now, the one that gives the most
    const lim = JOINTS.map(n => limiterOf(c(`j.${n}.limited`)));
    let limited = 255, most = -1;
    JOINTS.forEach((n, k) => { const p = Math.max(c(`j.${n}.tau_em`) * c(`j.${n}.w`), 0); if (lim[k] && p > most) { most = p; limited = k; } });
    return {
      live: false, t: this.t, bodies: this.buf, fist: mix3(xyz(i), xyz(j), s), elbow: [this.buf[o], this.buf[o + 1], this.buf[o + 2]],
      winding: JOINTS.map(n => c(`j.${n}.t_winding`)), limiter: lim, limited,
      contact: c("target.force") > 0, force: c("target.force"), depth: c("target.depth"), speed: c("fist.speed"), state: "replay",
      pad_pos: this.hit.pad.pos, pad_normal: this.hit.pad.normal, pad_half: null, pad_kind: this.hit.pad_kind,
    };
  }
}
